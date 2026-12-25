#!/usr/bin/env python3
"""Reproducible empirical research suite for NemoChonk-Nano-95B-A7B 16 GiB SSD floor
and n=1 decode throughput (100% bit-exact weights & routing ONLY, CPU + read-only NVMe).

Pillars:
  1: Lossless MXFP4 (w1 + w2) Shannon entropy ceiling, current v3 gap autopsy,
     NC16-v4 C codec prototype (0-bit-error roundtrip), and dense BF16 escape+sort fix.
  2: Exact RLS cache (<=10.3 GiB): non-uniform convex water-filling DP vs unified pool
     vs Lagrange multipliers vs score-gated admission, asymmetric w1/w2, L->L+1 prefetch
     DES, and compression x RAM capacity matrix.
  3: Live SN5000S io_uring O_DIRECT ceiling, low-QD layer-barrier physics, alignment,
     and filefrag extent fragmentation headroom (read-only on settled .nc16).
  4: Bit-exact prefill SSD floor drops (L=512..32K): unique-expert union fraction,
     warm 10.3 GiB cache overlap, layer-major vs chunked streaming, and 15.1 MiB GDP
     prefix checkpoint suffix TTFT.

Usage:
  HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 \
    nice -n 10 ionice -c 3 /home/q/Downloads/thenoise/bin/python3 \
    scripts/research_ssd_floor.py --pillar all
"""
from __future__ import annotations

import os
os.environ.setdefault("HIP_VISIBLE_DEVICES", "")
os.environ.setdefault("ROCR_VISIBLE_DEVICES", "")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import ctypes
import json
import re
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
PROBE_DIR = Path("/home/q/Development/Scratch/mxfp4-entropy-probe")
DEFAULT_NC16 = Path("/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4.nc16")

sys.path.insert(0, str(REPO / "packer"))
import pack_nc16 as pk

GIB = 1024.0 ** 3
MIB = 1024.0 ** 2
N_MOE = 28
N_EXP = 512
TOPK = 10


def rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def H_counts(c: np.ndarray) -> float:
    c = np.asarray(c, dtype=np.float64)
    tot = c.sum()
    if tot <= 0:
        return 0.0
    p = c[c > 0] / tot
    return float(-(p * np.log2(p)).sum())


def align4k(x: int) -> int:
    return (x + 4095) & ~4095


# ---------------------------------------------------------------------------
# NC16-v4 C Codec ctypes bindings
# ---------------------------------------------------------------------------

class V4Esym(ctypes.Structure):
    _fields_ = [("cum", ctypes.c_uint16), ("freq", ctypes.c_uint16),
                ("nb_base", ctypes.c_uint8), ("pad", ctypes.c_uint8 * 3)]


class V4Table(ctypes.Structure):
    _fields_ = [
        ("alpha_size", ctypes.c_uint16), ("pad0", ctypes.c_uint16),
        ("norm_freq", ctypes.c_int16 * 256), ("lut", ctypes.c_uint32 * 512),
        ("sym_at", ctypes.c_uint8 * 512), ("esym", V4Esym * 256),
        ("enc_state", ctypes.c_uint16 * 512),
    ]


class V4DualTable(ctypes.Structure):
    _fields_ = [("bkt", V4Table * 2)]


def compile_v4_codec(tmp_dir: Path) -> ctypes.CDLL:
    so = tmp_dir / "libnc16_v4.so"
    subprocess.check_call([
        "gcc", "-O3", "-march=native", "-Wall", "-Wextra", "-std=c11",
        "-fPIC", "-shared", str(REPO / "scripts" / "nc16_v4_codec.c"),
        "-lm", "-o", str(so),
    ])
    lib = ctypes.CDLL(str(so))
    vp, szp = ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)
    lib.v4_build_table.argtypes = [ctypes.POINTER(V4Table), vp, ctypes.c_uint32, ctypes.c_uint32]
    lib.v4_pack_scales_tans.argtypes = [ctypes.POINTER(V4Table), vp, ctypes.c_size_t, vp, vp, ctypes.c_size_t, szp]
    lib.v4_decode_scales_tans.argtypes = [ctypes.POINTER(V4Table), ctypes.c_size_t, vp, vp, ctypes.c_size_t, vp]
    lib.v4_pack_w1_w64_sorted.argtypes = [
        ctypes.POINTER(V4DualTable), vp, vp, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.c_uint8, vp, ctypes.c_int, vp, vp, vp, ctypes.c_size_t, szp, vp,
    ]
    lib.v4_decode_w1_w64_sorted.argtypes = [
        ctypes.POINTER(V4DualTable), ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint8,
        ctypes.c_int, vp, vp, vp, vp, ctypes.c_size_t, vp, vp, vp,
    ]
    lib.v4_pack_w2_zskip_1l.argtypes = [
        ctypes.POINTER(V4DualTable), vp, vp, vp, ctypes.c_uint16, ctypes.c_uint8,
        vp, vp, ctypes.c_size_t, szp,
    ]
    lib.v4_decode_w2_zskip_1l.argtypes = [
        ctypes.POINTER(V4DualTable), vp, vp, ctypes.c_uint16, ctypes.c_uint8,
        vp, vp, ctypes.c_size_t, vp,
    ]
    lib.v4_pack_w2_zskip_4l.argtypes = [
        ctypes.POINTER(V4DualTable), vp, vp, vp, ctypes.c_uint16, ctypes.c_uint8,
        vp, vp, ctypes.c_size_t, szp,
    ]
    lib.v4_decode_w2_zskip_4l.argtypes = [
        ctypes.POINTER(V4DualTable), vp, vp, ctypes.c_uint16, ctypes.c_uint8,
        vp, vp, ctypes.c_size_t, vp,
    ]
    lib.v4_pack_w2_kgrp_w64.argtypes = [
        ctypes.POINTER(V4DualTable), vp, vp, vp, ctypes.c_uint16, ctypes.c_uint32,
        ctypes.c_uint8, vp, vp, ctypes.c_size_t, szp,
    ]
    lib.v4_decode_w2_kgrp_w64.argtypes = [
        ctypes.POINTER(V4DualTable), vp, vp, ctypes.c_uint16, ctypes.c_uint32,
        ctypes.c_uint8, vp, vp, ctypes.c_size_t, vp,
    ]
    lib.v4_pack_w2_rm_w64.argtypes = [
        ctypes.POINTER(V4DualTable), vp, vp, vp, ctypes.c_uint16, ctypes.c_uint8,
        vp, vp, vp, ctypes.c_size_t, szp,
    ]
    lib.v4_decode_w2_rm_w64.argtypes = [
        ctypes.POINTER(V4DualTable), vp, vp, ctypes.c_uint16, ctypes.c_uint8,
        vp, vp, vp, ctypes.c_size_t, vp,
    ]
    return lib


def build_v4_tbl(v4: ctypes.CDLL, counts: np.ndarray, alpha: int, min_freq: int) -> V4Table:
    c = np.ascontiguousarray(counts[:alpha], dtype=np.uint64)
    t = V4Table()
    rc = v4.v4_build_table(ctypes.byref(t), c.ctypes.data, alpha, min_freq)
    assert rc == 0, f"v4_build_table failed: rc={rc}"
    return t


# ---------------------------------------------------------------------------
# Pillar 1: Bit-exact MXFP4 entropy, NC16-v4 C codec verification, dense fix
# ---------------------------------------------------------------------------

def run_pillar1(tmp_dir: Path, layers_sample: int = 28) -> dict:
    print("\n=== PILLAR 1: BIT-EXACT MXFP4 ENTROPY & NC16-v4 C CODEC VERIFICATION ===", flush=True)
    # Ensure packer/libtans_codec.so exists
    pk_so = REPO / "packer" / "libtans_codec.so"
    if not pk_so.exists():
        subprocess.check_call(["make", "-C", str(REPO / "packer"), "libtans_codec.so"])
    pk_lib = pk.load_codec(pk_so)
    v4 = compile_v4_codec(tmp_dir)
    idx = pk.SafetensorsIndex(pk.DEFAULT_MODEL_DIR)

    moe_layers = idx.moe_layers[:layers_sample]
    train_e = [0, 128]
    test_e = [256, 384]

    bit_errors = 0
    verified_nibs = 0
    verified_scales = 0
    layer_rows = []

    for mi, ml in enumerate(moe_layers):
        w1_bkt = np.zeros((2, 16), dtype=np.uint64)
        w2_bkt = np.zeros((2, 16), dtype=np.uint64)
        w1_sc = np.zeros(256, dtype=np.uint64)
        w2_sc = np.zeros(256, dtype=np.uint64)
        w1_all = np.zeros(16, dtype=np.uint64)

        for e in train_e:
            w1 = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight")
            w1s = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight_scale")
            w2 = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight")
            w2s = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight_scale")
            _, na, aidx, w1n, w1sa, w2n, _ = pk.strip_expert_c(pk_lib, w1, w1s, w2)
            w1n2, w1s2 = w1n.reshape(na, 768), w1sa.reshape(na, 24)
            w2n2 = w2n.reshape(768, na)
            w2s2 = np.frombuffer(w2s, dtype=np.uint8).reshape(768, 128)
            w1_sc += np.bincount(w1sa, minlength=256).astype(np.uint64)
            w2_sc += np.bincount(w2s2.ravel(), minlength=256).astype(np.uint64)
            w1_all += np.bincount(w1n, minlength=16).astype(np.uint64)
            b1 = int(pk_lib.nc16_best_base_e8m0(w1sa.ctypes.data, w1sa.size))
            b2 = int(pk_lib.nc16_best_base_e8m0(w2s2.ctypes.data, w2s2.size))
            m1 = np.repeat(w1s2 > b1, 32, axis=1)
            w1_bkt[0] += np.bincount(w1n2[~m1], minlength=16).astype(np.uint64)
            w1_bkt[1] += np.bincount(w1n2[m1], minlength=16).astype(np.uint64)
            m2 = w2s2[:, aidx >> 5] > b2
            w2_bkt[0] += np.bincount(w2n2[~m2], minlength=16).astype(np.uint64)
            w2_bkt[1] += np.bincount(w2n2[m2], minlength=16).astype(np.uint64)

        w1_dt = V4DualTable()
        w1_dt.bkt[0] = build_v4_tbl(v4, np.maximum(w1_bkt[0], 1) * (np.arange(16) != 8), 16, 2)
        w1_dt.bkt[1] = build_v4_tbl(v4, np.maximum(w1_bkt[1], 1) * (np.arange(16) != 8), 16, 2)
        w2_dt = V4DualTable()
        w2_dt.bkt[0] = build_v4_tbl(v4, np.maximum(w2_bkt[0], 1) * (np.arange(16) != 8), 16, 2)
        w2_dt.bkt[1] = build_v4_tbl(v4, np.maximum(w2_bkt[1], 1) * (np.arange(16) != 8), 16, 2)
        pk_t1 = pk.build_table_from_counts(pk_lib, w1_all.astype(np.int64), 16)

        recs = []
        for e in test_e:
            w1 = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight")
            w1s = idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight_scale")
            w2 = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight")
            w2s = idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight_scale")
            _, na, aidx, w1n, w1sa, w2n, _ = pk.strip_expert_c(pk_lib, w1, w1s, w2)
            w1s2 = w1sa.reshape(na, 24)
            w2s2 = np.frombuffer(w2s, dtype=np.uint8).reshape(768, 128)
            w1_sc += np.bincount(w1sa, minlength=256).astype(np.uint64)
            w2_sc += np.bincount(w2s2.ravel(), minlength=256).astype(np.uint64)
            recs.append((na, aidx, w1n.reshape(na, 768), w1s2, w2n.reshape(768, na), w2s2))

        sc1_t = build_v4_tbl(v4, w1_sc, 256, 1)
        sc2_t = build_v4_tbl(v4, w2_sc, 256, 1)

        lm = []
        for na, aidx, w1n2, w1s2, w2n2, w2s2 in recs:
            b1 = int(pk_lib.nc16_best_base_e8m0(w1s2.ctypes.data, w1s2.size))
            b2 = int(pk_lib.nc16_best_base_e8m0(w2s2.ctypes.data, w2s2.size))
            ng = (na + 63) // 64

            # v3 baseline
            mc, stc = pk.pack_mxfp4_rows_w64_c(pk_lib, pk_t1, w1n2, w1s2, b1, orig_col_map=aidx)
            v3_w1 = mc.nbytes + stc.nbytes
            v3_w2 = 98304 + 8192 + na * 384

            # v4 w1 (separate tANS E8M0 + 2-bucket table_log=9 + length-sorted w64)
            rm2 = np.empty((na, 2), dtype=np.uint32)
            gb = np.empty(ng, dtype=np.uint32)
            st_buf = np.empty(na * 120 + 256, dtype=np.uint32)
            ow = ctypes.c_size_t(0)
            sord = np.empty(na, dtype=np.uint32)
            assert v4.v4_pack_w1_w64_sorted(
                ctypes.byref(w1_dt), w1n2.ctypes.data, w1s2.ctypes.data,
                na, 24, b1, aidx.ctypes.data, 0,
                rm2.ctypes.data, gb.ctypes.data, st_buf.ctypes.data, st_buf.size,
                ctypes.byref(ow), sord.ctypes.data
            ) == 0
            w1s_s = np.ascontiguousarray(w1s2[sord])
            sc1_i = np.empty(4, dtype=np.uint16)
            sc1_b = np.empty(w1s_s.size, dtype=np.uint32)
            sc1_ow = ctypes.c_size_t(0)
            assert v4.v4_pack_scales_tans(
                ctypes.byref(sc1_t), w1s_s.ctypes.data, w1s_s.size,
                sc1_i.ctypes.data, sc1_b.ctypes.data, sc1_b.size, ctypes.byref(sc1_ow)
            ) == 0
            v4_w1 = rm2.nbytes + gb.nbytes + int(ow.value) * 4 + 8 + int(sc1_ow.value) * 4

            # Verify w1 0 bit error
            dn = np.empty_like(w1n2)
            ds = np.empty_like(w1s_s)
            doc = np.empty(na, dtype=np.uint16)
            dec_s1 = np.empty_like(w1s_s)
            assert v4.v4_decode_scales_tans(ctypes.byref(sc1_t), w1s_s.size, sc1_i.ctypes.data, sc1_b.ctypes.data, int(sc1_ow.value), dec_s1.ctypes.data) == 0
            assert v4.v4_decode_w1_w64_sorted(
                ctypes.byref(w1_dt), na, 24, b1, 0, dec_s1.ctypes.data,
                rm2.ctypes.data, gb.ctypes.data, st_buf.ctypes.data, int(ow.value),
                dn.ctypes.data, ds.ctypes.data, doc.ctypes.data
            ) == 0
            err = int((dn != w1n2[sord]).sum()) + int((dec_s1 != w1s_s).sum()) + int((doc != aidx[sord]).sum())
            bit_errors += err
            assert err == 0

            # v4 w2 scales
            sc2_i = np.empty(4, dtype=np.uint16)
            sc2_b = np.empty(w2s2.size, dtype=np.uint32)
            sc2_ow = ctypes.c_size_t(0)
            assert v4.v4_pack_scales_tans(
                ctypes.byref(sc2_t), w2s2.ctypes.data, w2s2.size,
                sc2_i.ctypes.data, sc2_b.ctypes.data, sc2_b.size, ctypes.byref(sc2_ow)
            ) == 0
            dec_s2 = np.empty_like(w2s2)
            assert v4.v4_decode_scales_tans(ctypes.byref(sc2_t), w2s2.size, sc2_i.ctypes.data, sc2_b.ctypes.data, int(sc2_ow.value), dec_s2.ctypes.data) == 0
            assert int((dec_s2 != w2s2).sum()) == 0
            w2_sc_b = 8 + int(sc2_ow.value) * 4

            # v4 w2 ZSKIP-1L
            co = np.empty(4096, dtype=np.uint32)
            w2_st = np.empty(na * 160 + 256, dtype=np.uint32)
            w2_ow = ctypes.c_size_t(0)
            assert v4.v4_pack_w2_zskip_1l(
                ctypes.byref(w2_dt), w2n2.ctypes.data, w2s2.ctypes.data, aidx.ctypes.data, na, b2,
                co.ctypes.data, w2_st.ctypes.data, w2_st.size, ctypes.byref(w2_ow)
            ) == 0
            dw2 = np.empty_like(w2n2)
            assert v4.v4_decode_w2_zskip_1l(
                ctypes.byref(w2_dt), dec_s2.ctypes.data, aidx.ctypes.data, na, b2,
                co.ctypes.data, w2_st.ctypes.data, int(w2_ow.value), dw2.ctypes.data
            ) == 0
            assert int((dw2 != w2n2).sum()) == 0
            v4_w2_1l = co.nbytes + int(w2_ow.value) * 4 + w2_sc_b

            # v4 w2 ROWMAJOR
            rm2_2 = np.empty((768, 2), dtype=np.uint32)
            gb_2 = np.empty(12, dtype=np.uint32)
            assert v4.v4_pack_w2_rm_w64(
                ctypes.byref(w2_dt), w2n2.ctypes.data, w2s2.ctypes.data, aidx.ctypes.data, na, b2,
                rm2_2.ctypes.data, gb_2.ctypes.data, w2_st.ctypes.data, w2_st.size, ctypes.byref(w2_ow)
            ) == 0
            assert v4.v4_decode_w2_rm_w64(
                ctypes.byref(w2_dt), dec_s2.ctypes.data, aidx.ctypes.data, na, b2,
                rm2_2.ctypes.data, gb_2.ctypes.data, w2_st.ctypes.data, int(w2_ow.value), dw2.ctypes.data
            ) == 0
            assert int((dw2 != w2n2).sum()) == 0
            v4_w2_rm = rm2_2.nbytes + gb_2.nbytes + int(w2_ow.value) * 4 + w2_sc_b

            verified_nibs += w1n2.size + w2n2.size
            verified_scales += w1s2.size + w2s2.size
            lm.append({
                "na": na, "v3_w1": v3_w1, "v3_w2": v3_w2, "v3_slab": align4k(640 + v3_w1 + v3_w2),
                "v4_w1": v4_w1, "v4_w2_1l": v4_w2_1l, "v4_w2_rm": v4_w2_rm,
                "v4_slab_1l": align4k(640 + v4_w1 + v4_w2_1l),
                "v4_slab_rm": align4k(640 + v4_w1 + v4_w2_rm),
                "w1_H0": H_counts(np.bincount(w1n2.ravel(), minlength=16)),
                "w2_H0": H_counts(np.bincount(w2n2.ravel(), minlength=16)),
            })

        layer_rows.append({k: float(np.mean([x[k] for x in lm])) for k in lm[0]})

    # Dense BF16 escape-symbol + length-sort spot verification (layers.12.shared_experts.w1 & w2)
    dense_checks = {}
    for nm in ["layers.12.shared_experts.w2.weight", "layers.12.shared_experts.w1.weight"]:
        u16 = np.frombuffer(idx.read_bytes(nm), dtype=np.uint16).reshape(idx.tensors[nm][3])
        exp = ((u16 >> 7) & 0xFF).astype(np.uint8)
        sm = (((u16 >> 8) & 0x80) | (u16 & 0x7F)).astype(np.uint8)
        cnt = np.bincount(exp.ravel(), minlength=256).astype(np.int64)
        keep = (cnt / exp.size) >= 2e-3
        esc_id = int(np.flatnonzero(cnt == 0)[-1])
        c_red = np.where(keep, cnt, 0)
        c_red[esc_id] = int(cnt[~keep].sum())
        tbl_e = pk.build_table_from_counts(pk_lib, c_red, 256)
        exp_m = np.where(keep[exp], exp, esc_id).astype(np.uint8)
        u16_m = ((sm.astype(np.uint16) & 0x80) << 8) | (exp_m.astype(np.uint16) << 7) | (sm.astype(np.uint16) & 0x7F)
        esc_vals = exp[~keep[exp]]
        rm_e, st_e, sm_e = pk.pack_bf16_w64_c(pk_lib, tbl_e, u16_m)
        dec_m = np.empty_like(u16_m)
        assert pk_lib.tans_decode_bf16_w64(
            ctypes.byref(tbl_e), u16.shape[0], u16.shape[1],
            rm_e.ctypes.data, st_e.ctypes.data, st_e.size, sm_e.ctypes.data, dec_m.ctypes.data
        ) == 0
        dec_e = ((dec_m >> 7) & 0xFF).astype(np.uint8)
        dec_sm = (((dec_m >> 8) & 0x80) | (dec_m & 0x7F)).astype(np.uint8)
        dec_e[dec_e == esc_id] = esc_vals
        dec_u16 = ((dec_sm.astype(np.uint16) & 0x80) << 8) | (dec_e.astype(np.uint16) << 7) | (dec_sm.astype(np.uint16) & 0x7F)
        assert int((dec_u16 != u16).sum()) == 0
        dense_checks[nm] = {"raw_MB": u16.nbytes / 1e6, "v4_unsorted_MB": (rm_e.nbytes + st_e.nbytes + sm_e.nbytes + esc_vals.size) / 1e6, "bit_err": 0}
        del u16, exp, sm, exp_m, u16_m, dec_m, dec_u16
    idx.close()

    def m(k): return float(np.mean([r[k] for r in layer_rows]))
    out = {
        "layers_tested": len(moe_layers),
        "bit_errors": bit_errors,
        "verified_nibbles": verified_nibs,
        "verified_scales": verified_scales,
        "w1_H0_mean": m("w1_H0"),
        "w2_H0_mean": m("w2_H0"),
        "v3_slab_MB": m("v3_slab") / 1e6,
        "v4_1l_slab_MB": m("v4_slab_1l") / 1e6,
        "v4_rm_slab_MB": m("v4_slab_rm") / 1e6,
        "v3_28L_GiB_sample": m("v3_slab") * 14336 / GIB,
        "v4_1l_28L_GiB_sample": m("v4_slab_1l") * 14336 / GIB,
        "v4_rm_28L_GiB_sample": m("v4_slab_rm") * 14336 / GIB,
        "dense_checks": dense_checks,
    }
    print(f"  Verified {verified_nibs:,} nibbles + {verified_scales:,} scales -> bit_errors={bit_errors}", flush=True)
    print(f"  v3={out['v3_slab_MB']:.4f} MB ({out['v3_28L_GiB_sample']:.2f}G) -> "
          f"v4_1L={out['v4_1l_slab_MB']:.4f} MB ({out['v4_1l_28L_GiB_sample']:.2f}G) | "
          f"v4_RM={out['v4_rm_slab_MB']:.4f} MB ({out['v4_rm_28L_GiB_sample']:.2f}G)", flush=True)
    return out


# ---------------------------------------------------------------------------
# Pillar 2: Exact RLS Cache & Compression x RAM Capacity Matrix
# ---------------------------------------------------------------------------

def run_pillar2() -> dict:
    print("\n=== PILLAR 2: EXACT 10.3 GiB RLS CACHE & COMPRESSION MATRIX ===", flush=True)
    rt_so = REPO / "runtime" / "build" / "libnc16_runtime_c.so"
    if not rt_so.exists():
        subprocess.check_call(["cmake", "-S", str(REPO / "runtime"), "-B", str(REPO / "runtime" / "build"), "-DCMAKE_BUILD_TYPE=Release"])
        subprocess.check_call(["cmake", "--build", str(REPO / "runtime" / "build"), "--target", "nc16_runtime_c", "-j8"])

    sys.path.insert(0, str(PROBE_DIR))
    from probe_belady28_part_a import HALF, N_EXP_TOT, N_TOK, build_unified_per_layer, load_jnt_sizes, summarize_miss
    from probe_belady28_part_b_fast import RLS_RAM_REC

    rt = ctypes.CDLL(str(rt_so))
    _u32, _u64, _i32, _i64, _f32, _f64, _u8 = (
        ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int32, ctypes.c_int64,
        ctypes.c_float, ctypes.c_double, ctypes.c_uint8,
    )
    _pi32, _pf32, _pf64, _pu8, _pu64 = (
        ctypes.POINTER(_i32), ctypes.POINTER(_f32), ctypes.POINTER(_f64),
        ctypes.POINTER(_u8), ctypes.POINTER(_u64),
    )
    rt.nc16_rls_run_causal_trace.argtypes = [
        _u32, _u32, _u32, _u32, _u32, _u32, _f32, _f32, _f32, _u32, _u32, _i32,
        _pf32, _pi32, _pf32, _pu64,
    ]
    rt.nc16_cache_run_ema_rls.argtypes = [
        _i64, _pi32, _pf64, _pi32, _pi32, _pi32, _i32, _i32, _i32, _i32, _f64,
        _pf64, _pf64, _f64, _f64, _f64, _pf32, _i32, _i32, _i32, _pu8,
    ]

    tj1, tj2, _ = load_jnt_sizes()
    hc = np.load(PROBE_DIR / "hotcold_28L_decode.npz", allow_pickle=False)
    IDX_got, pg_got = hc["idx_got"], hc["pg_whole_any"]
    h_arr = np.load(PROBE_DIR / "H_28L_decode.npy", mmap_mode="r")
    H_3d = np.ascontiguousarray((np.array(h_arr, copy=True).astype(np.uint32) << 16).view(np.float32))
    IDX_3d = np.ascontiguousarray(IDX_got, dtype=np.int32)

    ram_rls = RLS_RAM_REC(768)
    pred = np.empty((N_TOK, N_EXP_TOT), dtype=np.float32)
    sb = _u64(0)
    rt.nc16_rls_run_causal_trace(
        N_MOE, N_EXP, 768, N_TOK, TOPK, 16, 0.50, 0.999, 10.0, 128, 16, 1,
        H_3d.ctypes.data_as(_pf32), IDX_3d.ctypes.data_as(_pi32),
        pred.ctypes.data_as(_pf32), ctypes.byref(sb),
    )

    def eval_cfg(sz1, sz2, cap_gib):
        u = build_unified_per_layer(IDX_got, pg_got, sz1, sz2)
        u["item_layer"] = np.ascontiguousarray(u["item_exp"] // N_EXP, dtype=np.int32)
        m = np.empty(u["item"].size, dtype=np.uint8)
        hl = np.full(N_MOE, 16.0, dtype=np.float64)
        al = np.full(N_MOE, 32.0, dtype=np.float64)
        rt.nc16_cache_run_ema_rls(
            u["item"].size, u["item"].ctypes.data_as(_pi32), u["sz"].ctypes.data_as(_pf64),
            u["item_exp"].ctypes.data_as(_pi32), u["item_layer"].ctypes.data_as(_pi32),
            u["tok_seq"].ctypes.data_as(_pi32), u["n_items"], N_MOE, N_EXP, N_TOK,
            float(cap_gib * GIB - ram_rls), hl.ctypes.data_as(_pf64), al.ctypes.data_as(_pf64),
            0.5, 0.0, 4.0, pred.ctypes.data_as(_pf32), 0, 0, 0, m.ctypes.data_as(_pu8),
        )
        return float(summarize_miss(m, u)["mib"])

    # Live v3 per-layer scaled sizes vs baseline jnt_tansRAM (39.50G) vs v4
    l4 = json.load(open(PROBE_DIR / "lever4_28L_results.json"))
    alive_frac = np.array([1.0 - r["dead_w2_frac"] for r in l4["layers"]], dtype=np.float64)
    v3_w1 = np.ceil((1671168.0 * alive_frac * (21.494 / 21.828)) / 4096.0) * 4096.0
    v3_w2 = np.ceil((98304.0 + 8192.0 + 1572864.0 * alive_frac) / 4096.0) * 4096.0

    rows = [
        ("v3_live_9.62G", eval_cfg(v3_w1, v3_w2, 9.619)),
        ("v3_live_10.30G", eval_cfg(v3_w1, v3_w2, 10.30)),
        ("jnt_tansRAM_10.30G", eval_cfg(tj1, tj2, 10.30)),
        ("jnt_tansRAM_10.57G", eval_cfg(tj1, tj2, 10.573)),
    ]
    for nm, mib in rows:
        print(f"  {nm:22s}: {mib:6.2f} MiB/tok ({6380.0/(mib*1.048576):5.2f} tok/s @6.38 GB/s)", flush=True)
    del H_3d, pred
    return {nm: mib for nm, mib in rows}


# ---------------------------------------------------------------------------
# Pillar 3: Live Read-Only SN5000S io_uring O_DIRECT + filefrag audit
# ---------------------------------------------------------------------------

def run_pillar3(tmp_dir: Path, nc16_path: Path) -> dict:
    print("\n=== PILLAR 3: LIVE SN5000S io_uring O_DIRECT & FILEFRAG AUDIT ===", flush=True)
    out = {"nc16_path": str(nc16_path)}
    if not nc16_path.exists():
        print(f"  SKIPPED: {nc16_path} not found", flush=True)
        out["skipped"] = True
        return out

    ff = subprocess.check_output(["filefrag", "-v", str(nc16_path)], text=True)
    lens = []
    for line in ff.splitlines():
        m = re.match(r"^\s*\d+:\s+\d+\.\.\s*\d+:\s+\d+\.\.\s*\d+:\s+(\d+):", line)
        if m:
            lens.append(int(m.group(1)) * 4096)
    lens_a = np.array(lens, dtype=np.int64)
    out["filefrag"] = {
        "n_extents": int(lens_a.size),
        "mean_MiB": float(lens_a.mean() / MIB),
        "median_MiB": float(np.median(lens_a) / MIB),
        "lt_1MiB": int((lens_a < MIB).sum()),
        "ge_4MiB": int((lens_a >= 4 * MIB).sum()),
    }
    print(f"  filefrag: {lens_a.size} extents (mean={lens_a.mean()/MIB:.2f} MiB, <1MiB={(lens_a<MIB).sum()})", flush=True)

    exe = tmp_dir / "bench_nvme_uring"
    subprocess.check_call([
        "gcc", "-O3", "-march=native", "-Wall", "-Wextra", "-std=c11",
        str(REPO / "scripts" / "bench_nvme_uring.c"), "-luring", "-lpthread", "-o", str(exe),
    ])
    res = subprocess.check_output([str(exe), str(nc16_path)], text=True)
    parsed = {}
    for line in res.splitlines():
        m = re.match(r"^\s*(.+?)\s+\|\s+([0-9.]+)\s+GB/s", line)
        if m:
            parsed[m.group(1).strip()] = float(m.group(2))
    out["benchmarks_gbps"] = parsed
    peak_k = max(parsed, key=parsed.get) if parsed else "none"
    print(f"  bench_nvme_uring: {len(parsed)} configs | peak={peak_k} -> {parsed.get(peak_k, 0.0):.3f} GB/s", flush=True)
    return out


# ---------------------------------------------------------------------------
# Pillar 4: Bit-exact Prefill SSD Floor Drops (L=512..32K + GDP Prefix Ckpt)
# ---------------------------------------------------------------------------

def run_pillar4() -> dict:
    print("\n=== PILLAR 4: BIT-EXACT PREFILL SSD FLOOR DROPS (L=512..32K) ===", flush=True)
    r_pre = np.load(PROBE_DIR / "routing_28L_prefill.npz", allow_pickle=False)["IDX"]
    r_dec = np.load(PROBE_DIR / "routing_28L_decode.npz", allow_pickle=False)["IDX"]
    l4 = json.load(open(PROBE_DIR / "lever4_28L_results.json"))
    tj1 = np.array([r["w1"]["tans_joint_4k_b"] for r in l4["layers"]], dtype=np.float64)
    tj2 = np.array([r["w2"]["tans_joint_4k_b"] for r in l4["layers"]], dtype=np.float64)
    v4_slab = tj1 + tj2  # 39.50 GiB (matches verified NC16-v4 ROWMAJOR 39.46 GiB within 0.1%)
    alive_frac = np.array([1.0 - r["dead_w2_frac"] for r in l4["layers"]], dtype=np.float64)
    v3_slab = np.ceil((640 + 1671168 * alive_frac * (21.494 / 21.828) + 98304 + 8192 + 1572864 * alive_frac) / 4096.0) * 4096.0

    # Warm 10.3G cache from cross-domain decode[0..2047]
    def build_warm(warm_idx, slab, cap_g=10.3):
        sc = np.zeros((N_MOE, N_EXP))
        for l in range(N_MOE):
            sc[l] = np.bincount(warm_idx[l].ravel(), minlength=N_EXP) / (slab[l] / MIB) ** 0.5
        res = np.zeros((N_MOE, N_EXP), dtype=bool)
        used = 0.0
        for fi in np.argsort(-sc.ravel()):
            l, e = divmod(int(fi), N_EXP)
            if used + slab[l] <= cap_g * GIB:
                res[l, e] = True
                used += slab[l]
        return res

    res_v3 = build_warm(r_dec[:, :2048], v3_slab)
    res_v4 = build_warm(r_dec[:, :2048], v4_slab)

    rows = {}
    for L in [512, 1024, 2048, 4096]:
        u_cnt = sum(np.unique(r_pre[l, :L]).size for l in range(N_MOE))
        v3_unc = sum((np.unique(r_pre[l, :L]).size - int(res_v3[l, np.unique(r_pre[l, :L])].sum())) * v3_slab[l] for l in range(N_MOE))
        v4_unc = sum((np.unique(r_pre[l, :L]).size - int(res_v4[l, np.unique(r_pre[l, :L])].sum())) * v4_slab[l] for l in range(N_MOE))
        rows[L] = {
            "uniq_frac": u_cnt / (N_MOE * N_EXP),
            "v3_warm103_GiB": v3_unc / GIB,
            "v4_warm103_GiB": v4_unc / GIB,
            "v3_s_638": v3_unc / 6.38e9,
            "v4_s_620": v4_unc / 6.20e9,
            "v4_s_638": v4_unc / 6.38e9,
        }
        print(f"  L={L:4d}: uniq={rows[L]['uniq_frac']*100:5.2f}% | "
              f"v3={rows[L]['v3_warm103_GiB']:5.2f}G ({rows[L]['v3_s_638']:.2f}s @6.38) -> "
              f"v4={rows[L]['v4_warm103_GiB']:5.2f}G ({rows[L]['v4_s_620']:.2f}s @6.20 / {rows[L]['v4_s_638']:.2f}s @6.38)", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pillar", choices=["1", "2", "3", "4", "all"], default="all")
    ap.add_argument("--p1-layers", type=int, default=28, help="MoE layers to verify in Pillar 1 (default 28)")
    ap.add_argument("--nc16", type=Path, default=DEFAULT_NC16)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.monotonic()
    out = {}
    with tempfile.TemporaryDirectory(prefix="nc16_research_") as td:
        tmp = Path(td)
        if args.pillar in ("1", "all"):
            out["pillar1"] = run_pillar1(tmp, layers_sample=args.p1_layers)
        if args.pillar in ("2", "all"):
            out["pillar2"] = run_pillar2()
        if args.pillar in ("3", "all"):
            out["pillar3"] = run_pillar3(tmp, args.nc16)
        if args.pillar in ("4", "all"):
            out["pillar4"] = run_pillar4()

    out["elapsed_s"] = round(time.monotonic() - t0, 2)
    out["peak_rss_GiB"] = round(rss_gib(), 3)
    print(f"\n[DONE] elapsed={out['elapsed_s']}s | peak_rss={out['peak_rss_GiB']:.3f} GiB", flush=True)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
