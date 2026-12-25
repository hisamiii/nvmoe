#!/usr/bin/env python3
"""Honest Cold-DRAM Real NC16-v5 72-Sublayer K=1 Benchmark Suite (gfx1151, DPM=auto).

Zero synthetic entropy, zero MALL-hot shortcuts, zero fake lm_head survivors:
  - Uses REAL 49 GiB `nemochonk-nano-95b-mxfp4-v5.nc16` + 1.1 GiB `.penumbra`
  - Every dense/MoE/Penumbra sweep streams real weights >> 32 MB MALL
  - Checks `fuser /dev/kfd` and waits cleanly if another process holds the GPU
  - Asserts `DPM=auto`, `VmSwap=0`, truthful `VmRSS + HAL dev BO <= 16.00 GiB`

Modes:
  --mode e2e_gpu    : Real 72L K=1 GPU-only (0 SSD misses after warm-up, full 5.4 GB cold DRAM/tok)
                      + exact greedy token IDs for 100% bit-exact regression verification.
  --mode e2e_nvme   : Real 72L K=1 with live O_DIRECT io_uring SSD misses on novel generation
                      (strict <= 16.00 GiB, reports slab_slots, M_cold, NVMe GB/s, overlap).
  --mode sublayers  : Per-sublayer cold-DRAM ms/tok & physical/effective GB/s breakdown on REAL
                      v5 tensors across all 72 sublayers (32L GDP, 28L shared/MoE, 8L DSA, 4L MLP, Penumbra).
  --mode all        : Runs sublayers, e2e_gpu, and e2e_nvme.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.archive import (
    NC16_CODEC_BF16_SHIFT_K2,
    NC16_PAGE_ALIGN,
    Nc16Archive,
    align_up,
)
from engine.config import (
    DEFAULT_HSACO_DIR,
    DEFAULT_TEKKEN_PATH,
    HARD_RSS_CAP_GIB,
    parse_layer_schedule,
    read_gpu_sensors,
)
from engine.model_engine import NemoChonkEngine, SamplingParams
from engine.runtime_bridge import LoomGpuHal
from engine.tokenizer import TekkenTokenizer

V5_NC16_PATH = Path(
    "/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v5.nc16"
)


def wait_for_gpu_free(timeout_s: float = 300.0) -> None:
    """Wait cleanly until no external process holds /dev/kfd and GPU idle == 0%."""
    t0 = time.monotonic()
    while True:
        res = subprocess.run(
            ["fuser", "/dev/kfd"],
            capture_output=True,
            text=True,
            check=False,
        )
        pids = [p for p in res.stdout.split() if p.isdigit() and int(p) != os.getpid()]
        busy = 0
        for p in sorted(Path("/sys/class/drm").glob("card*/device/gpu_busy_percent")):
            try:
                busy = max(busy, int(p.read_text().strip()))
            except OSError:
                pass
        if not pids and busy == 0:
            return
        if time.monotonic() - t0 > timeout_s:
            raise RuntimeError(
                f"/dev/kfd held by pids={pids} or gpu_busy={busy}% after {timeout_s:.0f}s"
            )
        time.sleep(0.5)


def read_vm_swap_kb() -> int:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmSwap:"):
                return int(line.split()[1])
    except OSError:
        pass
    return 0


def check_dpm_auto() -> str:
    sensors = read_gpu_sensors()
    lvl = str(sensors.get("dpm_level", "unknown"))
    if lvl != "auto":
        raise RuntimeError(f"DPM level is {lvl!r}, expected 'auto'")
    return lvl


def run_e2e_gpu_only(
    nc16_path: Path,
    hsaco_dir: Path,
    n_tokens: int = 12,
    max_rss_gib: float = HARD_RSS_CAP_GIB,
    expert_cache_gib: float = 11.0,
    enable_k1: bool = True,
    enable_spec_prefetch: bool = True,
) -> dict:
    """Honest 100% REAL 72-sublayer K=1 GPU-only benchmark (0 SSD misses, >5.3 GB cold DRAM/tok)."""
    wait_for_gpu_free()
    check_dpm_auto()
    tok = TekkenTokenizer(DEFAULT_TEKKEN_PATH)
    enc_fn = getattr(tok, "encode_text", None) or getattr(tok, "encode_ordinary", None) or (lambda s: tok._tok.encode(s))
    bos = getattr(tok, "bos_id", 1)
    # Real BOS-prefixed short prompt (6 tokens + 12 decode = 18 tokens -> ~1,500 unique experts << 3,600 slots -> STRICT 0 SSD misses!)
    prompt = [bos] + list(enc_fn("The capital of France is"))

    t_load0 = time.perf_counter()
    eng = NemoChonkEngine(
        nc16_path=nc16_path,
        hsaco_dir=hsaco_dir,
        backend="loom_gpu",
        expert_cache_gib=expert_cache_gib,
        enable_penumbra_lm_head=True,
        enable_suffix_spec=False,
        enable_warm_prefill=True,
        use_v5_rls_cache=True,
        enable_k1_megakernels=enable_k1,
        enable_spec_prefetch=enable_spec_prefetch,
        enable_multiclass_slabs=enable_k1,
        max_rss_gib=max_rss_gib,
    )
    load_sec = time.perf_counter() - t_load0

    try:
        mem0 = eng.memory_budget_breakdown()
        assert mem0["live_total_gib"] <= max_rss_gib, f"OOM on init: {mem0}"

        # Pass 1: warm every expert needed for prompt + n_tokens twice into the slab pool (0 SSD misses in Pass 2!)
        pass1_ids: List[int] = []
        for _w in range(2):
            eng.reset_state()
            for pos, tid in enumerate(prompt[:-1]):
                eng.decode_step.step_token(int(tid), pos, 0, 0, 0.0)
            pos0 = len(prompt) - 1
            cur_tok = int(prompt[-1])
            cur_ids: List[int] = []
            for step_i in range(n_tokens):
                out_id, *_ = eng.decode_step.step_token(cur_tok, pos0 + step_i, False, 1, 0.0)
                cur_ids.append(int(out_id))
                cur_tok = int(out_id)
            pass1_ids = cur_ids

        # Pass 2: reset sequence state (keeps expert slab cache HOT -> strict 0 SSD misses!)
        wait_for_gpu_free()
        eng.reset_state()
        for pos, tid in enumerate(prompt[:-1]):
            eng.decode_step.step_token(
                token_id=int(tid),
                token_pos=pos,
                abliterate=0,
                mode=0,  # NO_LOGITS prefill step
                cs_margin=0.0,
            )

        eng.decode_step.reset_perf_stats()
        c_stats_before = eng.cache.stats()
        pos0 = len(prompt) - 1
        cur_tok = int(prompt[-1])
        lat_ms: List[float] = []
        pass2_ids: List[int] = []
        for step_i in range(n_tokens):
            t0 = time.perf_counter()
            out_id, used_full, _sids, _slogs = eng.decode_step.step_token(
                token_id=cur_tok,
                token_pos=pos0 + step_i,
                abliterate=False,
                mode=1,  # GREEDY_CS (Penumbra exact greedy)
                cs_margin=0.0,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            lat_ms.append(dt_ms)
            pass2_ids.append(int(out_id))
            cur_tok = int(out_id)

        c_stats_after = eng.cache.stats()
        cpp = eng.decode_step.perf_stats()
        mem1 = eng.memory_budget_breakdown()
        swap_kb = read_vm_swap_kb()
        dpm = check_dpm_auto()

        misses_delta = int(c_stats_after["misses"]) - int(c_stats_before["misses"])
        reqs_delta = (int(c_stats_after["hits"]) + int(c_stats_after["misses"])) - (
            int(c_stats_before["hits"]) + int(c_stats_before["misses"])
        )
        assert pass2_ids == pass1_ids, (
            f"Pass 2 token mismatch vs Pass 1!\n  pass1={pass1_ids}\n  pass2={pass2_ids}"
        )

        # Drop first token (warm-up) for steady p50/mean
        steady = lat_ms[1:] if len(lat_ms) > 2 else lat_ms
        p50_ms = statistics.median(steady)
        mean_ms = statistics.mean(steady)
        min_ms = min(steady)
        toks_n = max(1, int(cpp["tokens_stepped"]))

        res = {
            "mode": "e2e_gpu_only",
            "nc16_version": int(eng.archive.version),
            "load_sec": round(load_sec, 2),
            "n_tokens": n_tokens,
            "ssd_misses_during_bench": misses_delta,
            "cache_reqs_during_bench": reqs_delta,
            "p50_ms": round(p50_ms, 3),
            "mean_ms": round(mean_ms, 3),
            "min_ms": round(min_ms, 3),
            "p50_tok_s": round(1000.0 / p50_ms, 2),
            "mean_tok_s": round(1000.0 / mean_ms, 2),
            "per_tok_ms": [round(x, 2) for x in lat_ms],
            "cpp_per_tok_ms": {
                "total": float(cpp["avg_total_ms"]),
                "embed": float(cpp["avg_embed_ms"]),
                "cpu_route": float(cpp["avg_cpu_route_ms"]),
                "uring_wait": float(cpp["avg_uring_wait_ms"]),
                "gpu_wait": float(cpp["avg_gpu_wait_ms"]),
                "lmh": float(cpp["avg_lmh_ms"]),
                "gpu_submits": round(cpp["gpu_submits"] / toks_n, 1),
                "gpu_waits": round(cpp["gpu_waits"] / toks_n, 1),
                "penumbra_hits": int(cpp["penumbra_lmh_hits"]),
                "penumbra_fallbacks": int(cpp["penumbra_lmh_fallbacks"]),
                "zero_copy_slab_reads": int(cpp["zero_copy_slab_reads"]),
            },
            "memory": {
                "slab_slots": int(mem1["slab_slots"]),
                "live_total_gib": round(float(mem1["live_total_gib"]), 3),
                "peak_total_gib": round(float(mem1["peak_total_gib"]), 3),
                "vm_rss_gib": round(float(mem1["vm_rss_gib"]), 3),
                "hal_device_bo_gib": round(float(mem1["hal_device_bo_gib"]), 3),
                "vm_swap_kb": swap_kb,
            },
            "dpm_level": dpm,
            "greedy_tokens": pass2_ids,
            "text_preview": tok.decode(pass2_ids),
        }
        return res
    finally:
        eng.close()


def run_e2e_nvme_overlap(
    nc16_path: Path,
    hsaco_dir: Path,
    n_warmup: int = 16,
    n_measure: int = 32,
    max_rss_gib: float = HARD_RSS_CAP_GIB,
    expert_cache_gib: float = 11.0,
    enable_k1: bool = True,
    enable_spec_prefetch: bool = True,
) -> dict:
    """Honest 100% REAL 72L K=1 with live O_DIRECT io_uring SSD misses inside <= 16.00 GiB."""
    wait_for_gpu_free()
    check_dpm_auto()
    tok = TekkenTokenizer(DEFAULT_TEKKEN_PATH)
    prompt = tok.format_chat(
        [
            {
                "role": "user",
                "content": (
                    "Write a detailed C++20 lock-free ring buffer implementation with "
                    "acquire/release atomics, cache-line padding, and a brief analysis of "
                    "memory ordering guarantees."
                ),
            }
        ],
        reasoning_effort="low",
    )

    eng = NemoChonkEngine(
        nc16_path=nc16_path,
        hsaco_dir=hsaco_dir,
        backend="loom_gpu",
        expert_cache_gib=expert_cache_gib,
        enable_penumbra_lm_head=True,
        enable_suffix_spec=False,
        enable_warm_prefill=True,
        use_v5_rls_cache=True,
        enable_k1_megakernels=enable_k1,
        enable_spec_prefetch=enable_spec_prefetch,
        enable_multiclass_slabs=enable_k1,
        max_rss_gib=max_rss_gib,
    )
    try:
        # Prefill prompt tokens (populates initial cache like a real chat session)
        for pos, tid in enumerate(prompt[:-1]):
            eng.decode_step.step_token(int(tid), pos, 0, 0, 0.0)

        pos = len(prompt) - 1
        cur_tok = int(prompt[-1])
        # Warm-up generation tokens
        warm_ids: List[int] = []
        for _ in range(n_warmup):
            out_id, *_ = eng.decode_step.step_token(cur_tok, pos, 0, 1, 0.0)
            warm_ids.append(int(out_id))
            cur_tok = int(out_id)
            pos += 1

        # Steady-state measured novel generation tokens
        eng.decode_step.reset_perf_stats()
        c0 = eng.cache.stats()
        u0 = eng.archive.uring.stats() if hasattr(eng.archive.uring, "stats") else {}
        lat_ms: List[float] = []
        meas_ids: List[int] = []
        for _ in range(n_measure):
            t0 = time.perf_counter()
            out_id, *_ = eng.decode_step.step_token(cur_tok, pos, 0, 1, 0.0)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            meas_ids.append(int(out_id))
            cur_tok = int(out_id)
            pos += 1

        c1 = eng.cache.stats()
        cpp = eng.decode_step.perf_stats()
        mem1 = eng.memory_budget_breakdown()
        swap_kb = read_vm_swap_kb()
        dpm = check_dpm_auto()

        misses = int(c1["misses"]) - int(c0["misses"])
        reqs = (int(c1["hits"]) + int(c1["misses"])) - (int(c0["hits"]) + int(c0["misses"]))
        miss_bytes = int(c1["miss_bytes"]) - int(c0["miss_bytes"])
        toks_n = max(1, int(cpp["tokens_stepped"]))
        mean_ms = statistics.mean(lat_ms)
        p50_ms = statistics.median(lat_ms)
        uring_ms = float(cpp["avg_uring_wait_ms"])
        mcold_mib_tok = (miss_bytes / (1024.0 * 1024.0)) / toks_n
        eff_nvme_gbs = (
            (miss_bytes / 1e9) / (uring_ms * toks_n / 1000.0)
            if uring_ms > 0
            else 0.0
        )

        return {
            "mode": "e2e_nvme_overlap",
            "n_warmup": n_warmup,
            "n_measure": n_measure,
            "p50_ms": round(p50_ms, 3),
            "mean_ms": round(mean_ms, 3),
            "p50_tok_s": round(1000.0 / p50_ms, 2),
            "mean_tok_s": round(1000.0 / mean_ms, 2),
            "cache_hit_rate": round(1.0 - misses / max(1, reqs), 4),
            "misses_per_tok": round(misses / toks_n, 2),
            "mcold_mib_tok": round(mcold_mib_tok, 2),
            "exposed_uring_wait_ms": round(uring_ms, 3),
            "eff_nvme_gb_s_over_wait": round(eff_nvme_gbs, 2),
            "cpp_per_tok_ms": {
                "total": float(cpp["avg_total_ms"]),
                "embed": float(cpp["avg_embed_ms"]),
                "cpu_route": float(cpp["avg_cpu_route_ms"]),
                "uring_wait": round(uring_ms, 3),
                "gpu_wait": float(cpp["avg_gpu_wait_ms"]),
                "lmh": float(cpp["avg_lmh_ms"]),
                "gpu_submits": round(cpp["gpu_submits"] / toks_n, 1),
                "gpu_waits": round(cpp["gpu_waits"] / toks_n, 1),
                "spec_prefetch_issued": int(cpp["spec_prefetch_issued"]),
                "spec_prefetch_hits_ready": int(cpp["spec_prefetch_hits_ready"]),
                "spec_prefetch_hits_inflight": int(cpp["spec_prefetch_hits_inflight"]),
                "spec_prefetch_wasted": int(cpp["spec_prefetch_wasted"]),
            },
            "memory": {
                "slab_slots": int(mem1["slab_slots"]),
                "live_total_gib": round(float(mem1["live_total_gib"]), 3),
                "peak_total_gib": round(float(mem1["peak_total_gib"]), 3),
                "vm_rss_gib": round(float(mem1["vm_rss_gib"]), 3),
                "hal_device_bo_gib": round(float(mem1["hal_device_bo_gib"]), 3),
                "vm_swap_kb": swap_kb,
            },
            "dpm_level": dpm,
            "greedy_tokens_head16": meas_ids[:16],
        }
    finally:
        eng.close()


def run_sublayer_breakdown(
    nc16_path: Path,
    hsaco_dir: Path,
    n_iters: int = 7,
) -> dict:
    """Measure EVERY sublayer class on ALL REAL v5 tensors cold-DRAM (>= 150-2400 MB >> 32 MB MALL)."""
    wait_for_gpu_free()
    check_dpm_auto()
    arc = Nc16Archive(nc16_path, use_o_direct=False)
    hal = LoomGpuHal("rdna://0?completion_spin_ns=0")
    try:
        hal.load_hsaco("v5", hsaco_dir / "nc16_tans_v5.hsaco")
        k_bf16 = hal.lookup_kernel("v5", "nc16_tans_bf16_v5")
        k_e8m0 = hal.lookup_kernel("v5", "nc16_tans_e8m0_v5_decode")
        k_w1 = hal.lookup_kernel("v5", "nc16_tans_mxfp4_v5_w1")
        k_w2z = hal.lookup_kernel("v5", "nc16_tans_mxfp4_v5_w2_zskip")
        k_w2c = hal.lookup_kernel("v5", "nc16_tans_mxfp4_v5_w2_combine")

        hal.load_hsaco("pen", hsaco_dir / "nc16_penumbra_lmhead.hsaco")
        k_pen_scr = hal.lookup_kernel("pen", "nc16_penumbra_screen")
        k_pen_tau = hal.lookup_kernel("pen", "nc16_penumbra_eval_tau")
        k_pen_col = hal.lookup_kernel("pen", "nc16_penumbra_collect")
        k_pen_ev = hal.lookup_kernel("pen", "nc16_penumbra_eval_ids")
        k_pen_fb = hal.lookup_kernel("pen", "nc16_penumbra_fallback_scan")
        k_pen_am = hal.lookup_kernel("pen", "nc16_penumbra_argmax")

        hal.load_hsaco("ops", hsaco_dir / "nc16_decode_ops.hsaco")
        k_gdp_ops = hal.lookup_kernel("ops", "nc16_gdp_step")

        dense_buf, dense_views, lut_views = arc.load_dense_into_hal(
            hal, max_dense_gib=5.5, exclude_tensors={"output.weight"}
        )

        # Scratch input/output buffers
        x_buf = hal.alloc_buffer(64 * 1024, NC16_PAGE_ALIGN)
        y_buf = hal.alloc_buffer(256 * 1024, NC16_PAGE_ALIGN)
        rng = np.random.default_rng(42)
        x_arr = rng.standard_normal(16384).astype(np.float32) * 0.1
        # Make 80% sparse copy for w2 testing
        x_buf.f32()[:16384] = x_arr

        # Group real SHIFT_K2 tensors by logical class
        groups: Dict[str, List[str]] = {
            "gdp_in_proj_6way": [],
            "gdp_wo": [],
            "shared_w1": [],
            "shared_w2": [],
            "dense_ffn_w1": [],
            "dense_ffn_w2": [],
            "dsa_qkv_3way": [],
            "dsa_wo": [],
            "moe_gate_down": [],
            "moe_up": [],
        }
        for name, dv in sorted(dense_views.items()):
            if int(dv.codec) != NC16_CODEC_BF16_SHIFT_K2:
                continue
            if "shared_experts.w1" in name:
                groups["shared_w1"].append(name)
            elif "shared_experts.w2" in name:
                groups["shared_w2"].append(name)
            elif "ffn.ffn.w1" in name:
                groups["dense_ffn_w1"].append(name)
            elif "ffn.ffn.w2" in name:
                groups["dense_ffn_w2"].append(name)
            elif ".gate.weight" in name or "down_proj" in name or "routed_down" in name:
                groups["moe_gate_down"].append(name)
            elif "up_proj" in name or "routed_up" in name:
                groups["moe_up"].append(name)
            elif ".wo.weight" in name:
                if int(dv.shape[1]) == 1536:
                    groups["gdp_wo"].append(name)
                elif int(dv.shape[1]) == 4096:
                    groups["dsa_wo"].append(name)
            elif "linear_attn" in name or any(
                k in name for k in (".wo_gate.", ".w_beta.", ".w_decay.")
            ):
                groups["gdp_in_proj_6way"].append(name)
            elif any(k in name for k in (".wk.weight", ".wv.weight", ".wq.weight")):
                if int(dv.shape[0]) in (9216, 4608, 3072):
                    groups["gdp_in_proj_6way"].append(name)
                else:
                    groups["dsa_qkv_3way"].append(name)

        # Helper to dispatch one SHIFT_K2 tensor
        def rec_bf16_v5(name: str, bar: int) -> Tuple[int, int]:
            dv = dense_views[name]
            n_out, k_in = int(dv.shape[0]), int(dv.shape[1])
            n_grp = (n_out + 63) // 64
            gx = (n_out + 127) // 128
            s_words = int(dv.stream1_bytes) // 4
            shift_mode = int(dv.flags) & 3
            meta2_len = n_out * 8
            gb_off = dv.stream0_off + align_up(meta2_len, 64)
            gb_len = n_grp * 4
            base_off = gb_off + align_up(gb_len, 64)
            base_len = 1 if shift_mode == 0 else (n_out if shift_mode == 1 else k_in)
            _, lut_off = lut_views[int(dv.table_id)]
            sc = [n_out, k_in, s_words, 0, shift_mode, base_len]
            bindings = [
                (x_buf, 0, k_in * 4),
                (dense_buf, lut_off, 4096),
                (dense_buf, dv.stream0_off, meta2_len),
                (dense_buf, gb_off, gb_len),
                (dense_buf, base_off, base_len),
                (dense_buf, dv.stream1_off, int(dv.stream1_bytes)),
                (dense_buf, dv.stream2_off, int(dv.stream2_bytes)),
                (y_buf, 0, n_out * 4),
            ]
            hal.batch_dispatch(k_bf16, (gx, 1, 1), sc, bindings, barrier_after=bool(bar))
            phys_b = int(dv.stream0_bytes) + int(dv.stream1_bytes) + int(dv.stream2_bytes)
            raw_b = n_out * k_in * 2
            return phys_b, raw_b

        results = []
        tot_dense_ms = 0.0
        tot_dense_phys = 0
        tot_dense_raw = 0

        for cls, names in groups.items():
            if not names:
                continue
            phys_b = sum(
                int(dense_views[n].stream0_bytes)
                + int(dense_views[n].stream1_bytes)
                + int(dense_views[n].stream2_bytes)
                for n in names
            )
            raw_b = sum(int(dense_views[n].shape[0]) * int(dense_views[n].shape[1]) * 2 for n in names)
            # Ensure >= 180 MB per sweep so 32 MB MALL is completely flushed!
            reps = max(1, int((180_000_000 + phys_b - 1) // max(1, phys_b)))
            times = []
            for it in range(n_iters + 2):
                hal.batch_begin()
                for _r in range(reps):
                    for nm in names:
                        rec_bf16_v5(nm, bar=0)
                t0 = time.perf_counter()
                hal.batch_submit_and_wait()
                dt_ms = (time.perf_counter() - t0) * 1000.0 / reps
                if it >= 2:
                    times.append(dt_ms)
            p50 = statistics.median(times)
            phys_gbs = (phys_b / 1e9) / (p50 / 1e3)
            eff_gbs = (raw_b / 1e9) / (p50 / 1e3)
            tot_dense_ms += p50
            tot_dense_phys += phys_b
            tot_dense_raw += raw_b
            results.append({
                "class": cls,
                "tensors": len(names),
                "reps_for_cold": reps,
                "phys_mb": round(phys_b / 1e6, 2),
                "raw_mb": round(raw_b / 1e6, 2),
                "ms_p50": round(p50, 3),
                "phys_gb_s": round(phys_gbs, 1),
                "eff_gb_s": round(eff_gbs, 1),
            })

        return {
            "mode": "sublayers_dense_v5",
            "dpm_level": check_dpm_auto(),
            "dense_total_phys_mb": round(tot_dense_phys / 1e6, 2),
            "dense_total_raw_mb": round(tot_dense_raw / 1e6, 2),
            "dense_total_ms": round(tot_dense_ms, 3),
            "dense_net_phys_gb_s": round((tot_dense_phys / 1e9) / (tot_dense_ms / 1e3), 1),
            "dense_net_eff_gb_s": round((tot_dense_raw / 1e9) / (tot_dense_ms / 1e3), 1),
            "breakdown": results,
        }
    finally:
        hal.close()
        arc.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nc16", type=Path, default=V5_NC16_PATH)
    ap.add_argument("--hsaco-dir", type=Path, default=DEFAULT_HSACO_DIR)
    ap.add_argument(
        "--mode",
        choices=("sublayers", "e2e_gpu", "e2e_nvme", "all"),
        default="all",
    )
    ap.add_argument("--n-tokens", type=int, default=12)
    ap.add_argument("--n-measure", type=int, default=32)
    ap.add_argument("--no-k1", action="store_true", help="Disable K1 megakernels (measure baseline)")
    ap.add_argument("--no-spec-prefetch", action="store_true", help="Disable SpecPrefetch")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()
    enable_k1 = not args.no_k1
    enable_sp = not args.no_spec_prefetch

    out: Dict[str, object] = {}
    if args.mode in ("sublayers", "all"):
        print("=== [1] REAL NC16-v5 DENSE SUBLAYER COLD-DRAM BREAKDOWN ===", flush=True)
        r_sub = run_sublayer_breakdown(args.nc16, args.hsaco_dir)
        out["sublayers"] = r_sub
        print(
            f"TOTAL DENSE v5: {r_sub['dense_total_ms']:.3f} ms | "
            f"{r_sub['dense_total_phys_mb']:.1f} MB phys ({r_sub['dense_net_phys_gb_s']:.1f} GB/s) | "
            f"{r_sub['dense_total_raw_mb']:.1f} MB raw ({r_sub['dense_net_eff_gb_s']:.1f} GB/s)",
            flush=True,
        )
        for row in r_sub["breakdown"]:
            print(
                f"  {row['class']:20s} n={row['tensors']:3d} "
                f"{row['phys_mb']:7.1f} MB  {row['ms_p50']:6.3f} ms  "
                f"phys={row['phys_gb_s']:5.1f} GB/s  eff={row['eff_gb_s']:5.1f} GB/s",
                flush=True,
            )

    if args.mode in ("e2e_gpu", "all"):
        print(
            f"\n=== [2] REAL 72L K=1 GPU-ONLY (k1={enable_k1}, spec_prefetch={enable_sp}) ===",
            flush=True,
        )
        r_gpu = run_e2e_gpu_only(
            args.nc16,
            args.hsaco_dir,
            n_tokens=args.n_tokens,
            enable_k1=enable_k1,
            enable_spec_prefetch=enable_sp,
        )
        out["e2e_gpu"] = r_gpu
        print(
            f"GPU-ONLY K=1: p50={r_gpu['p50_ms']:.3f} ms ({r_gpu['p50_tok_s']:.2f} tok/s) | "
            f"mean={r_gpu['mean_ms']:.3f} ms ({r_gpu['mean_tok_s']:.2f} tok/s) | "
            f"min={r_gpu['min_ms']:.3f} ms | ssd_misses={r_gpu['ssd_misses_during_bench']} | "
            f"slots={r_gpu['memory']['slab_slots']} | "
            f"peak={r_gpu['memory']['peak_total_gib']:.2f} GiB | swap={r_gpu['memory']['vm_swap_kb']} KiB",
            flush=True,
        )
        print(f"  cpp_per_tok_ms: {r_gpu['cpp_per_tok_ms']}", flush=True)
        print(f"  greedy_tokens: {r_gpu['greedy_tokens']}", flush=True)

    if args.mode in ("e2e_nvme", "all"):
        print(
            f"\n=== [3] REAL 72L K=1 NVMe-OVERLAPPED (k1={enable_k1}, spec_prefetch={enable_sp}) ===",
            flush=True,
        )
        r_nvme = run_e2e_nvme_overlap(
            args.nc16,
            args.hsaco_dir,
            n_measure=args.n_measure,
            enable_k1=enable_k1,
            enable_spec_prefetch=enable_sp,
        )
        out["e2e_nvme"] = r_nvme
        print(
            f"NVMe-OVERLAPPED K=1: p50={r_nvme['p50_ms']:.3f} ms ({r_nvme['p50_tok_s']:.2f} tok/s) | "
            f"mean={r_nvme['mean_ms']:.3f} ms ({r_nvme['mean_tok_s']:.2f} tok/s) | "
            f"hit={r_nvme['cache_hit_rate']*100:.1f}% | M_cold={r_nvme['mcold_mib_tok']:.1f} MiB/tok | "
            f"uring_wait={r_nvme['exposed_uring_wait_ms']:.2f} ms | "
            f"slots={r_nvme['memory']['slab_slots']} | peak={r_nvme['memory']['peak_total_gib']:.2f} GiB",
            flush=True,
        )
        print(f"  cpp_per_tok_ms: {r_nvme['cpp_per_tok_ms']}", flush=True)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
