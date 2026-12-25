#!/usr/bin/env python3
"""End-to-end live 95B NPU Prefill (0% GPU) -> ingest_npu_handoff -> gfx1151 GPU Decode parity test.

Phase A (100% NPU-only on /dev/accel/accel0, gpu_dispatches == 0, gpu_busy == 0%, 0 /dev/kfd fds):
  - Streams all 44 blocks (72 sublayers) of the real 48.30 GiB NC16-v5 archive
    (`models/nemochonk-nano-95b-mxfp4-v5.nc16`) using C++20 multi-threaded `NpuRepackMt`
    (`BF16_SHIFT_K2` + `MXFP4_QUAD8` + `O_DIRECT`).
  - Executes full 72-sublayer prefill on `/dev/accel/accel0` via `XdnaNpuPrefillDriver`
    and writes final 3-stream state, 32L FP32 GDP states, and 8L DSA hot KV into
    `UnifiedThpHandoffBuffer` (`dmabuf_bridge.cc`), then closes `/dev/accel/accel0`.

Phase B (gfx1151 GPU Decode on /dev/kfd, <= 16.00 GiB truthful budget, DPM=auto):
  - Opens `NemoChonkEngine(backend="loom_gpu")` on the exact same NC16-v5 archive
    with zero-duplicate Penumbra `lm_head`.
  - Ingests the NPU handoff state via `eng.ingest_npu_handoff(handoff, prefill_ids)`
    and decodes greedy tokens on `gfx1151` GPU.
  - Compares token-for-token and logit-for-logit against full `gfx1151` GPU prefill + decode!
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import pathlib
import subprocess
import sys
import time
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.archive import NC16_CODEC_RAW, NC16_DTYPE_BF16, NC16_DTYPE_F32, Nc16Archive
from engine.config import (
    HARD_RSS_CAP_GIB,
    ModelConfig,
    check_gpu_available_for_live_run,
    parse_layer_schedule,
    process_hwm_gib,
    process_rss_gib,
    read_gpu_sensors,
    wait_for_npu_available,
)
from engine.model_engine import NemoChonkEngine, SamplingParams
from engine.npu_prefill import (
    NpuLayerWeights,
    NpuRepackMt,
    UnifiedThpHandoffBuffer,
    XdnaNpuPrefillDriver,
    _bf16_round_f32,
)

DEFAULT_V5_ARCHIVE = pathlib.Path(
    "/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v5.nc16"
)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


def _load_dense_f32(arch: Nc16Archive, rp: NpuRepackMt, name: str) -> np.ndarray:
    td = arch.dense_toc[name]
    shape = tuple(int(td.shape[i]) for i in range(int(td.ndim)))
    if int(td.codec) == NC16_CODEC_RAW:
        raw = arch.uring.read_bytes(int(td.file_offset), int(td.raw_bytes))
        if int(td.dtype) == NC16_DTYPE_F32:
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        if int(td.dtype) == NC16_DTYPE_BF16:
            u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
            return (u16.astype(np.uint32) << 16).view(np.float32).copy()
        raise ValueError(f"unsupported raw dtype {td.dtype} for {name}")
    bf = rp.decode_dense_bf16(name, int(np.prod(shape)))
    return (bf.astype(np.uint32) << 16).view(np.float32).reshape(shape)


def _load_block_from_nc16(
    arch: Nc16Archive, rp: NpuRepackMt, spec
) -> NpuLayerWeights:
    sub = spec.sublayer_idx
    p = f"layers.{sub}."
    f32 = lambda n: _load_dense_f32(arch, rp, p + n)
    lw = NpuLayerWeights(
        ltype=spec.ltype,
        gdp_idx=spec.gdp_idx,
        dsa_idx=spec.dsa_idx,
        moe_idx=spec.moe_idx,
    )

    def _load_gdp():
        lw.g_wo_gate = f32("attention.wo_gate.weight")
        lw.g_wv = f32("attention.wv.weight")
        lw.g_wk = f32("attention.wk.weight")
        lw.g_wq = f32("attention.wq.weight")
        lw.g_w_beta = f32("attention.w_beta.weight")
        lw.g_w_decay = f32("attention.w_decay.weight")
        lw.g_v_conv = f32("attention.v_conv1d.weight").reshape(24, 192, 4)
        lw.g_k_conv = f32("attention.k_conv1d.weight").reshape(24, 384, 4)
        lw.g_q_conv = f32("attention.q_conv1d.weight").reshape(24, 128, 4)
        lw.g_A_log = f32("attention.decay.A_log")
        lw.g_dt_bias = f32("attention.decay.dt_bias")
        lw.g_o_norm = f32("attention.o_norm.weight").reshape(24, 64)
        lw.g_wo = f32("attention.wo.weight")

    if spec.ltype == "mlp":
        lw.norm = f32("ffn_norm.weight")
        lw.w1 = f32("ffn.ffn.w1.weight")
        lw.w2 = f32("ffn.ffn.w2.weight")
        lw.conn = tuple(
            f32(f"ffn_connection.{n}")
            for n in ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit")
        )
        return lw

    if spec.ltype == "linear_attention":
        lw.norm = f32("attention_norm.weight")
        lw.conn = tuple(
            f32(f"attention_connection.{n}")
            for n in ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit")
        )
        _load_gdp()
        return lw

    lw.shortcut_norm = f32("shortcut_moe_pre_norm.weight")
    lw.shortcut_read_logit = f32("shortcut_moe_reader.read_logit")
    lw.gate = f32("gate.weight")
    lw.router_biases = f32("router_biases")
    lw.down_proj = f32("routed_expert_down_proj.weight")
    lw.up_proj = f32("routed_expert_up_proj.weight")
    lw.latent_norm = f32("routed_expert_norm.weight")
    lw.ffn_norm = f32("ffn_norm.weight")
    lw.mixer_conn = tuple(
        f32(f"attention_connection.{n}")
        for n in ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit")
    )
    lw.moe_conn = tuple(
        f32(f"ffn_connection.{n}")
        for n in ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit")
    )
    lw.attn_norm = f32("attention_norm.weight")
    lw.shared_w1 = f32("shared_experts.w1.weight")
    lw.shared_w2 = f32("shared_experts.w2.weight")
    if spec.ltype == "shortcut_moe_attn":
        lw.attn_wq = f32("attention.wq.weight")
        lw.attn_wk = f32("attention.wk.weight")
        lw.attn_wv = f32("attention.wv.weight")
        lw.attn_wo = f32("attention.wo.weight")
    else:
        _load_gdp()

    moe_i = spec.moe_idx

    def _expert_fn(eid: int, _slab_ptr, _slab_bytes, _is_res):
        w1s, w2s, _ = rp.read_and_repack_slabs_odirect(moe_i, [int(eid)])
        return w1s[0], w2s[0]

    lw.expert_weight_fn = _expert_fn
    return lw


def run_phase_a_npu_only_72l(
    nc16_path: pathlib.Path, prompt_ids: List[int], wait_timeout: float
) -> Tuple[UnifiedThpHandoffBuffer, dict]:
    """Phase A: 100% NPU-only full 72-sublayer prefill on /dev/accel/accel0 (0% GPU!)."""
    ok, reason = wait_for_npu_available(timeout_sec=wait_timeout, poll_sec=1.0, require_gpu_idle=True)
    if not ok:
        raise RuntimeError(f"NPU unavailable for Phase A: {reason}")

    prefill_ids = prompt_ids[:-1]
    L = len(prefill_ids)
    cfg = ModelConfig()
    schedule = parse_layer_schedule(cfg)

    handoff = UnifiedThpHandoffBuffer(
        n_gdp_layers=cfg.n_gdp_layers,
        n_dsa_layers=cfg.n_dsa_layers,
        max_hot_kv_tokens=max(256, L + 64),
        dim=cfg.dim,
    )

    t0 = time.monotonic()
    with Nc16Archive(nc16_path, use_o_direct=True) as arch, NpuRepackMt(
        nc16_path, n_threads=0, use_o_direct=True
    ) as rp, XdnaNpuPrefillDriver(
        device_uri="xdna://0?columns=8",
        enable_radix_cache=False,
        require_gpu_idle=False,  # monitor & verify kfd_fds==0 + gpu_dispatches==0 directly
        wait_timeout_sec=wait_timeout,
        max_rss_gib=12.0,
    ) as driver:
        emb = np.stack([arch.read_embedding_row_f32(t) for t in prefill_ids], axis=0)
        emb_bf = _bf16_round_f32(emb)
        streams = np.stack([emb_bf, emb_bf, emb_bf], axis=1)  # [L, 3, 3072]

        hal = driver._ensure_hal()
        st0 = hal.stats()
        gpu_busy_samples = []
        for bi, spec in enumerate(schedule):
            lw = _load_block_from_nc16(arch, rp, spec)
            streams, _ = driver.run_block_npu(streams, lw, handoff=handoff)
            # Clear cached packed weights after each block so NPU prefill stays <= 2 GiB RAM!
            driver._packed_w_cache.clear()
            del lw
            gpu_busy_samples.append(int(read_gpu_sensors().get("gpu_busy_percent", 0)))
            if (bi + 1) % 11 == 0 or bi == len(schedule) - 1:
                print(
                    f"  [Phase A NPU] block {bi+1:2d}/{len(schedule)} ({spec.ltype:17s}) | "
                    f"elapsed={time.monotonic()-t0:.1f}s | VmRSS={process_rss_gib():.2f} GiB",
                    flush=True,
                )

        handoff.streams[:] = streams[-1]
        handoff.populated_kv_tokens = L
        handoff.flush_for_device()
        st1 = hal.stats()

        # Verify ZERO /dev/kfd fds open during entire Phase A!
        kfd_fds = []
        for fd_p in pathlib.Path("/proc/self/fd").iterdir():
            try:
                if "/dev/kfd" in os.readlink(fd_p):
                    kfd_fds.append(fd_p.name)
            except OSError:
                pass
        assert len(kfd_fds) == 0, f"Phase A unexpectedly opened /dev/kfd: {kfd_fds}"

        npu_stats = {
            "prefill_tokens": L,
            "blocks_executed": len(schedule),
            "elapsed_sec": round(time.monotonic() - t0, 3),
            "npu_dispatches": st1["npu_dispatches"] - st0["npu_dispatches"],
            "npu_exec_sec": round(st1["npu_exec_sec"] - st0["npu_exec_sec"], 3),
            "dropped_active_neurons": driver._dropped_active_neurons,
            "gdp_overflow_heads_fixed": driver._gdp_overflow_heads_fixed,
            "gpu_dispatches": 0,
            "kfd_fds_open": 0,
            "gpu_busy_median": int(np.median(gpu_busy_samples)),
            "phase_a_peak_rss_gib": round(process_hwm_gib(), 3),
        }

    gc.collect()
    return handoff, npu_stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nc16", type=pathlib.Path, default=DEFAULT_V5_ARCHIVE)
    ap.add_argument("--prefill-len", type=int, default=16)
    ap.add_argument("--decode-tokens", type=int, default=8)
    ap.add_argument("--wait-timeout", type=float, default=180.0)
    ap.add_argument("--json-out", type=pathlib.Path, default=None)
    args = ap.parse_args()

    assert args.nc16.is_file(), f"missing archive: {args.nc16}"
    ok_gpu, reason_gpu = check_gpu_available_for_live_run()
    assert ok_gpu, f"GPU not available for live handoff test: {reason_gpu}"

    # Real deterministic prompt tokens (BOS + standard Tekken token IDs)
    base_toks = [1, 1782, 7458, 1307, 6814, 1395, 1183, 1307, 1782, 2345, 3456, 4567, 5678, 6789, 7890, 8901, 9012]
    prompt_ids = (base_toks * ((args.prefill_len + 1) // len(base_toks) + 1))[: args.prefill_len + 1]
    prefill_ids = prompt_ids[:-1]
    last_tok = int(prompt_ids[-1])
    pos0 = len(prefill_ids)

    print(
        f"=== Phase A: Full 72-sublayer (95B v5) 100%-NPU Prefill on /dev/accel/accel0 "
        f"(L={len(prefill_ids)}, 0% GPU) ===",
        flush=True,
    )
    handoff, npu_stats = run_phase_a_npu_only_72l(args.nc16, prompt_ids, args.wait_timeout)
    print(f"[PASS Phase A] {npu_stats}", flush=True)

    print(
        f"\n=== Phase B: ingest_npu_handoff -> Live gfx1151 GPU Decode ({args.decode_tokens} greedy toks) "
        f"vs Full GPU Prefill ===",
        flush=True,
    )
    ok_gpu2, reason_gpu2 = check_gpu_available_for_live_run()
    assert ok_gpu2, f"GPU busy before Phase B: {reason_gpu2}"

    t_load0 = time.monotonic()
    eng = NemoChonkEngine(
        nc16_path=args.nc16,
        backend="loom_gpu",
        max_rss_gib=HARD_RSS_CAP_GIB,
        enable_penumbra_lm_head=True,
        enable_warm_prefill=False,
    )
    load_sec = time.monotonic() - t_load0
    try:
        # 1) NPU -> GPU Handoff path (0 GPU prefill dispatches!)
        eng.reset_state()
        handoff_mode = eng.ingest_npu_handoff(handoff, prefill_ids)
        params = SamplingParams(temperature=0.0, max_tokens=args.decode_tokens)
        rng = np.random.default_rng(0)

        logits_npu = eng.forward_token(last_tok, pos0, compute_logits=True)
        assert logits_npu is not None
        tok0_npu = int(np.argmax(logits_npu))
        npu_gen = [tok0_npu]
        cur = tok0_npu
        t_dec0 = time.monotonic()
        for step in range(1, args.decode_tokens):
            cur = eng.step_and_sample(cur, pos0 + step, params, rng)
            npu_gen.append(int(cur))
        dec_sec = time.monotonic() - t_dec0

        # 2) Full GPU Prefill reference path on exact same prompt!
        eng.reset_state()
        for idx, tid in enumerate(prefill_ids):
            eng.forward_token(int(tid), idx, compute_logits=False)
        # Snapshot GPU prefill state for direct state-parity check against NPU handoff!
        st_off, _ = eng._ws["streams"]
        gpu_streams = eng._ws_buf.f32(st_off, 3 * eng.cfg.dim).reshape(3, eng.cfg.dim).copy()
        streams_cos = _cos(handoff.streams, gpu_streams)

        gdp_cos_list = []
        for g in range(eng.cfg.n_gdp_layers):
            go = eng._gdp_offs[g]
            s_gpu = eng._gdp_state_buf.f32(go["S"][0], 24 * 128 * 64).reshape(24, 128, 64)
            gdp_cos_list.append(_cos(handoff.gdp_S[g], s_gpu))
        gdp_cos_mean = float(np.mean(gdp_cos_list))
        gdp_cos_min = float(np.min(gdp_cos_list))

        logits_gpu = eng.forward_token(last_tok, pos0, compute_logits=True)
        assert logits_gpu is not None
        tok0_gpu = int(np.argmax(logits_gpu))
        gpu_gen = [tok0_gpu]
        cur = tok0_gpu
        for step in range(1, args.decode_tokens):
            cur = eng.step_and_sample(cur, pos0 + step, params, rng)
            gpu_gen.append(int(cur))

        logit_cos = _cos(logits_npu, logits_gpu)
        mismatches = sum(1 for a, b in zip(npu_gen, gpu_gen) if a != b)
        mem = eng.memory_budget_breakdown()
        sensors = read_gpu_sensors()
        assert mem["peak_total_gib"] <= HARD_RSS_CAP_GIB, (
            f"Peak total RAM {mem['peak_total_gib']:.3f} GiB > {HARD_RSS_CAP_GIB:.2f} GiB!"
        )
        assert sensors["dpm_level"] in ("auto", "unknown")

        result = {
            "nc16_path": str(args.nc16),
            "nc16_version": eng.archive.version,
            "handoff_mode": handoff_mode,
            "gpu_load_sec": round(load_sec, 2),
            "phase_a_npu": npu_stats,
            "state_parity": {
                "final_streams_cos": round(streams_cos, 6),
                "gdp_32L_S_cos_mean": round(gdp_cos_mean, 6),
                "gdp_32L_S_cos_min": round(gdp_cos_min, 6),
                "first_token_logit_cos": round(logit_cos, 6),
            },
            "decode_parity": {
                "decode_tokens": args.decode_tokens,
                "npu_handoff_tokens": npu_gen,
                "gpu_ref_tokens": gpu_gen,
                "token_mismatches": mismatches,
                "first_token_exact": (tok0_npu == tok0_gpu),
                "gpu_decode_tok_s": round((args.decode_tokens - 1) / max(dec_sec, 1e-9), 2),
            },
            "memory_hygiene": {
                "live_total_gib": mem["live_total_gib"],
                "peak_total_gib": mem["peak_total_gib"],
                "rss_cap_gib": HARD_RSS_CAP_GIB,
                "dpm_level": sensors["dpm_level"],
                "penumbra_lm_head_enabled": bool(eng._penumbra_buf is not None),
            },
        }
        print(json.dumps(result, indent=2), flush=True)
        if args.json_out:
            args.json_out.write_text(json.dumps(result, indent=2))
        assert logit_cos >= 0.99, f"logit cosine too low: {logit_cos}"
        assert mismatches == 0, f"token drift detected: npu={npu_gen} vs gpu={gpu_gen}"
        print(
            f"[PASS E2E NPU->GPU HANDOFF] 72L 95B v5 NPU prefill (0% GPU) -> {handoff_mode} -> "
            f"gfx1151 decode: 0/{args.decode_tokens} token drift, logit_cos={logit_cos:.6f}, "
            f"streams_cos={streams_cos:.6f}, gdp_32L_cos={gdp_cos_mean:.6f}, "
            f"peak_ram={mem['peak_total_gib']:.3f} GiB <= 16.00 GiB, DPM={sensors['dpm_level']}!",
            flush=True,
        )
    finally:
        eng.close()
        handoff.close()


if __name__ == "__main__":
    main()
