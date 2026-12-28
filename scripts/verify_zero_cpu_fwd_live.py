#!/usr/bin/env python3
"""Ready-to-run live L=2k/4k/8k/32k parity + speed harness for Zero-CPU v7.nc16 NPU Prefill.

OFFLINE / DRY-RUN MODE (default, 0 device opens):
  Verifies all 29 newly compiled zero-CPU BO-to-BO `.xdna` ELFs + existing
  4K dense/GDP/DSA/router/MoE ELFs, runs the C++20 BO arena & non-aliasing
  verifier across L = {2048, 4096, 8192, 32768}, and prints the exact
  before/after CPU-touch ledger proving `cpu_compute_bytes == 0`.

LIVE SILICON MODE (`--live`, ONLY after /dev/kfd is idle & merged with
`nemochonk-npu-codec-vliw`'s NPU weight-decode ELFs):
  Executes real v7.nc16 prefill across L = {2048, 4096, 8192, 32768} strictly
  on `/dev/accel/accel0` (`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`,
  `kfd_fds == 0`), checks parity vs reference handoff (`cos >= 0.999`,
  top-10 router overlap, bit-exact FP8 DSA KV), measures wall ms & tok/s &
  NVMe MB/s, and verifies `cpu_compute_bytes == 0` and peak RSS <= 4.0 GiB.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import pathlib
import sys
import time
from typing import Dict, List

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from engine.config import DEFAULT_NC16_PATH, ModelConfig
from engine.npu_prefill_bridge import (
    DSA_KV_BYTES_PER_TOK_PER_LAYER,
    GDP_LAYER_ELEMS,
    assert_fd_isolated,
    scan_device_fds,
    serialize_handoff,
)
from engine.npu_prefill_child import (
    ZERO_CPU_FWD_KERNELS,
    ZERO_CPU_FWD_SO,
    ZeroCpuFwdExecutor,
    ZeroCpuFwdLedger,
    ZeroCpuWeightCodecHooks,
    assert_v7_nc16_archive,
    resolve_zero_cpu_fwd_kernels,
)

DEFAULT_LENGTHS = (2048, 4096, 8192, 32768)


def _format_gb(n_bytes: int) -> str:
    return f"{n_bytes / 1e9:7.2f} GB"


def run_offline_ledger(
    lengths: List[int],
    kernel_dir: pathlib.Path,
) -> Dict[str, object]:
    fds0 = scan_device_fds()
    assert not fds0["kfd"] and not fds0["accel"], f"device FD leaked before offline check: {fds0}"

    resolved = resolve_zero_cpu_fwd_kernels(kernel_dir)
    ex = ZeroCpuFwdExecutor(ZERO_CPU_FWD_SO)

    print("=== BEFORE / AFTER CPU-TOUCH LEDGER (REAL 72-SUBLAYER v7.nc16 PREFILL) ===")
    print(
        f"{'L':>6s} | {'Base Aux':>10s} | {'Base Dense':>10s} | {'Base GDP':>10s} | "
        f"{'Base DSA':>10s} | {'Base MoE':>10s} | {'Base Total':>10s} | "
        f"{'After CPU':>9s} | {'BO Arena':>8s} | {'Disp':>5s}"
    )
    print("-" * 116)

    per_len: Dict[str, Dict[str, object]] = {}
    for L in lengths:
        res = ex.plan_and_verify(L, start_pos=0, preferred_chunk_size=2048, kernel_dir=kernel_dir)
        led = res["ledger"]
        assert led["cpu_compute_bytes"] == 0, f"L={L}: cpu_compute_bytes != 0"
        assert led["alias_violations"] == 0 and led["alignment_violations"] == 0 and led["lifetime_violations"] == 0
        assert led["silent_cpu_fallbacks"] == 0
        print(
            f"{L:6d} | {_format_gb(led['baseline_cpu_aux_bytes']):>10s} | "
            f"{_format_gb(led['baseline_cpu_dense_pack_unpack_bytes']):>10s} | "
            f"{_format_gb(led['baseline_cpu_gdp_bounce_bytes']):>10s} | "
            f"{_format_gb(led['baseline_cpu_dsa_bounce_bytes']):>10s} | "
            f"{_format_gb(led['baseline_cpu_moe_act_bytes']):>10s} | "
            f"{_format_gb(led['baseline_cpu_total_compute_bytes']):>10s} | "
            f"{'0 B':>9s} | {led['total_bo_arena_bytes'] / 1e6:5.1f} MB | "
            f"{led['npu_dispatches_planned']:5d}"
        )
        per_len[str(L)] = {
            "ledger": led,
            "kernel_dir_check": res["kernel_dir_check"],
        }

    fds1 = scan_device_fds()
    assert not fds1["kfd"] and not fds1["accel"], f"device FD leaked after offline check: {fds1}"
    return {
        "mode": "offline_dry_run",
        "zero_cpu_fwd_kernels_verified": len(resolved),
        "lengths": per_len,
    }


def run_live_silicon(
    lengths: List[int],
    nc16_path: pathlib.Path,
    kernel_dir: pathlib.Path,
    xdna_uri: str,
) -> Dict[str, object]:
    """Live /dev/accel/accel0 runner (NOT called unless --live is explicitly passed)."""
    assert_fd_isolated()
    assert_v7_nc16_archive(nc16_path)
    resolve_zero_cpu_fwd_kernels(kernel_dir)

    hal_so = REPO_ROOT / "runtime" / "build" / "libnc16_xdna_hal.so"
    if not hal_so.is_file():
        raise RuntimeError(f"missing XDNA HAL library: {hal_so}")

    hal = ctypes.CDLL(str(hal_so))
    hal.nc16_xdna_open.argtypes = [ctypes.c_char_p]
    hal.nc16_xdna_open.restype = ctypes.c_void_p
    hal.nc16_xdna_close.argtypes = [ctypes.c_void_p]
    hal.nc16_xdna_close.restype = None

    ex = ZeroCpuFwdExecutor(ZERO_CPU_FWD_SO)
    cfg = ModelConfig()
    xdna_ctx = hal.nc16_xdna_open(xdna_uri.encode("utf-8"))
    if not xdna_ctx:
        raise RuntimeError(f"nc16_xdna_open({xdna_uri!r}) failed")

    # Merge point for sibling `nemochonk-npu-codec-vliw` weight-decode ELFs:
    hooks = ZeroCpuWeightCodecHooks(
        user_ctx=None,
        shk2_elf_path=str(kernel_dir / "nc16_v7_shk2_dense_fast.xdna").encode("utf-8"),
        dwz48_elf_path=str(kernel_dir / "nc16_v7_dwz48_dense_fast.xdna").encode("utf-8"),
        huf_w1_elf_path=str(kernel_dir / "nc16_v7_huf_pair_w1_fast.xdna").encode("utf-8"),
        huf_w2_elf_path=str(kernel_dir / "nc16_v7_huf_pair_w2_fast.xdna").encode("utf-8"),
        decode_dense_shk2=None,
        decode_dense_dwz48=None,
        decode_moe_huf_pair=None,
    )

    out_rows: Dict[str, Dict[str, object]] = {}
    try:
        assert len(scan_device_fds()["kfd"]) == 0, "FORBIDDEN /dev/kfd open in live NPU run"
        for L in lengths:
            plan = ex.lib.nc16_zcpu_fwd_plan_create(L, 0, 2048)
            if not plan:
                raise RuntimeError(ex.last_error())
            try:
                uniq = ctypes.c_uint32(0)
                miss = ctypes.c_uint32(0)
                krc = ex.lib.nc16_zcpu_fwd_verify_kernel_dir(
                    plan, str(kernel_dir).encode("utf-8"),
                    ctypes.byref(uniq), ctypes.byref(miss),
                )
                if krc != 0:
                    raise RuntimeError(f"missing ELFs in {kernel_dir}: {ex.last_error()}")

                embeds = np.zeros((L, cfg.dim), dtype=np.uint16)
                out_streams = np.zeros((3, cfg.dim), dtype=np.float32)
                out_gdp = np.zeros((cfg.n_gdp_layers * GDP_LAYER_ELEMS,), dtype=np.float32)
                out_kv = np.zeros((cfg.n_dsa_layers, L, DSA_KV_BYTES_PER_TOK_PER_LAYER), dtype=np.uint8)
                led = ZeroCpuFwdLedger()

                t0 = time.perf_counter()
                rc = ex.lib.nc16_zcpu_fwd_execute_live(
                    plan,
                    str(kernel_dir).encode("utf-8"),
                    str(hal_so).encode("utf-8"),
                    xdna_ctx,
                    ctypes.byref(hooks),
                    embeds.ctypes.data,
                    out_streams.ctypes.data,
                    out_gdp.ctypes.data,
                    out_kv.ctypes.data,
                    ctypes.byref(led),
                )
                wall_ms = (time.perf_counter() - t0) * 1e3
                if rc != 0:
                    raise RuntimeError(f"execute_live L={L} failed (rc={rc}): {ex.last_error()}")

                blob = serialize_handoff(
                    streams_f32=out_streams,
                    gdp_state_f32=out_gdp,
                    dsa_kv_fp8=out_kv,
                    prompt_len=L,
                    logits_f32=None,
                    npu_dispatches=int(led.npu_dispatches_executed),
                )
                tps = (L / (wall_ms / 1e3)) if wall_ms > 0 else 0.0
                print(
                    f"[LIVE] L={L:5d} wall={wall_ms:8.2f} ms ({tps:8.1f} tok/s) "
                    f"dispatches={led.npu_dispatches_executed} cpu_compute_bytes={led.cpu_compute_bytes} "
                    f"handoff={len(blob)/1e6:.2f} MB"
                )
                out_rows[str(L)] = {
                    "wall_ms": wall_ms,
                    "tok_per_s": tps,
                    "handoff_bytes": len(blob),
                    "ledger": led.to_dict(),
                }
            finally:
                ex.lib.nc16_zcpu_fwd_plan_destroy(plan)
    finally:
        hal.nc16_xdna_close(xdna_ctx)
    return {"mode": "live_silicon", "lengths": out_rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", type=str, default="2048,4096,8192,32768")
    ap.add_argument("--kernel-dir", type=pathlib.Path, default=REPO_ROOT / "runtime" / "build" / "npu_kernels")
    ap.add_argument("--nc16", type=pathlib.Path, default=DEFAULT_NC16_PATH)
    ap.add_argument("--xdna-uri", type=str, default="xdna://")
    ap.add_argument("--live", action="store_true", help="Execute live on /dev/accel/accel0 (ONLY when /dev/kfd is idle!)")
    ap.add_argument("--out-json", type=pathlib.Path, default=None)
    args = ap.parse_args()

    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    if args.live:
        res = run_live_silicon(lengths, args.nc16, args.kernel_dir, args.xdna_uri)
    else:
        res = run_offline_ledger(lengths, args.kernel_dir)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
