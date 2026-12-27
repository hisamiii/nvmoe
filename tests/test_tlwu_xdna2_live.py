#!/usr/bin/env python3
"""Live XDNA2 silicon end-to-end verification for #1064:
Real 424.8M tlwu Q3_G64 parallel block-16 DFlash2 on /dev/accel/accel0 via
nc16_tlwu_daemon (--backend xdna2) and engine/tlwu_daemon_client.py.

Hardware & safety redlines:
  * Exclusively uses /dev/accel/accel0 (XDNA2 NPU). Never opens /dev/kfd.
  * Verifies daemon VmHWM <= 220 MiB and VmSwap == 0.
  * Verifies full end-to-end parity vs exact CPU reference (TlwuNumpyRef) on
    real target token_embd + real 262,144-vocab Penumbra lm_head (block-16
    hidden states, logits cosine, and greedy argmax top-1 draft tokens).
  * Benchmarks 100 consecutive propose() calls end-to-end over shm+futex ->
    Xdna2LoomBackend -> /dev/accel/accel0 -> reply, reporting min/p50/p95 ms
    and achieved GB/s.
  * Verifies clean shutdown, PR_SET_PDEATHSIG parent-death cleanup, and 0
    stray processes or /dev/accel/accel0 holders after exit.
"""

from __future__ import annotations

import ctypes
import math
import os
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "kernels" / "npu"))

from engine.tlwu_daemon_client import (  # noqa: E402
    Bf16TapBytes,
    EXT_HIDDEN_BYTES,
    HIDDEN_DIM,
    TlwuDaemonClient,
    default_model_path,
    find_daemon_bin,
)
import gen_tlwu_dflash2_npu as g  # noqa: E402

MODEL_PATH = default_model_path()
NC16_PATH = "/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v5.nc16"
PENUMBRA_PATH = "/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v5.nc16.penumbra"
XDNA_ELF = str(ROOT / "kernels" / "npu" / "nc16_tlwu_dflash2_b16.xdna")
HAL_SO = str(ROOT / "runtime" / "build" / "libnc16_xdna_hal.so")
PENUMBRA_SO = str(ROOT / "runtime" / "build" / "libnc16_penumbra_lmhead.so")

VMHWM_CAP_MIB = 220.0
W_5L_MB = (g.N_LAYERS * g.W_LAYER_TOTAL_BYTES) / 1e6  # 168.59136 MB


def _proc_status_kib(pid: int, field: str) -> int | None:
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith(field + ":"):
                    return int(line.split()[1])
    except (FileNotFoundError, ProcessLookupError):
        return None
    return None


def _scan_proc_fds(pid: int) -> tuple[list[str], list[str]]:
    kfd, accel = [], []
    fd_dir = f"/proc/{pid}/fd"
    for entry in os.listdir(fd_dir):
        try:
            tgt = os.readlink(f"{fd_dir}/{entry}")
        except OSError:
            continue
        if tgt.startswith("/dev/kfd"):
            kfd.append(tgt)
        elif tgt.startswith("/dev/accel"):
            accel.append(tgt)
    return kfd, accel


def _accel0_holders() -> list[tuple[int, str]]:
    holders = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        try:
            for fd in os.listdir(f"/proc/{pid}/fd"):
                try:
                    tgt = os.readlink(f"/proc/{pid}/fd/{fd}")
                except OSError:
                    continue
                if tgt.startswith("/dev/accel"):
                    try:
                        cmd = open(f"/proc/{pid}/comm").read().strip()
                    except OSError:
                        cmd = "?"
                    holders.append((pid, cmd))
                    break
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    return holders


def _stray_daemons() -> list[int]:
    pids = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            parts = open(f"/proc/{entry}/cmdline", "rb").read().split(b"\0")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if parts and parts[0].endswith(b"nc16_tlwu_daemon"):
            pids.append(int(entry))
    return pids


def _read_nc16_embed_row(nc16_path: str, token_id: int) -> np.ndarray:
    with open(nc16_path, "rb") as f:
        hdr = f.read(304)
        embed_offset, _, embed_rows, embed_cols, embed_stride, _ = struct.unpack_from("<QQIIII", hdr, 168)
        assert embed_cols == HIDDEN_DIM and token_id < embed_rows
        f.seek(embed_offset + token_id * embed_stride)
        raw = f.read(HIDDEN_DIM * 2)
    return g._bf16_bytes_to_f32(raw, (HIDDEN_DIM,))


def _f32_to_bf16_bytes(x: np.ndarray) -> bytes:
    return g._f32_to_bf16_u16(x).tobytes()


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a.ravel(), b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b)))


def _pct(sorted_vals: list[float], q: float) -> float:
    idx = min(len(sorted_vals) - 1, max(0, int(math.ceil(q * len(sorted_vals))) - 1))
    return sorted_vals[idx]


def load_penumbra():
    pen = ctypes.CDLL(PENUMBRA_SO)
    pen.nc16_penumbra_create.restype = ctypes.c_void_p
    pen.nc16_penumbra_destroy.argtypes = [ctypes.c_void_p]
    pen.nc16_penumbra_load.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    pen.nc16_penumbra_load.restype = ctypes.c_int
    pen.nc16_penumbra_reconstruct_rows.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint16),
    ]
    pen.nc16_penumbra_reconstruct_rows.restype = ctypes.c_int
    pen.nc16_penumbra_query_top1.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
    ]
    pen.nc16_penumbra_query_top1.restype = ctypes.c_int
    ph = pen.nc16_penumbra_create()
    assert ph, "nc16_penumbra_create failed"
    rc = pen.nc16_penumbra_load(ph, PENUMBRA_PATH.encode())
    assert rc == 0, f"nc16_penumbra_load failed rc={rc}"
    return pen, ph


def test_live_parity_and_latency() -> dict:
    daemon_bin = find_daemon_bin()
    assert daemon_bin, "nc16_tlwu_daemon binary not found"
    assert os.path.isfile(XDNA_ELF), f"missing ELF: {XDNA_ELF}"
    assert os.path.isfile(HAL_SO), f"missing HAL: {HAL_SO}"
    assert os.path.isfile(NC16_PATH), f"missing .nc16: {NC16_PATH}"
    assert os.path.isfile(PENUMBRA_PATH), f"missing .penumbra: {PENUMBRA_PATH}"

    ref = g.TlwuNumpyRef(MODEL_PATH)
    pen, ph = load_penumbra()

    # Reconstruct 4,096 real lm_head rows for dense logits cosine check (rows 0..4095 include common tokens!)
    n_sample_rows = 4096
    w_sample_u16 = np.empty((n_sample_rows, HIDDEN_DIM), dtype=np.uint16)
    rc = pen.nc16_penumbra_reconstruct_rows(
        ph, 0, n_sample_rows, w_sample_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
    )
    assert rc == 0, "nc16_penumbra_reconstruct_rows failed"
    w_sample_f32 = (w_sample_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)

    client = TlwuDaemonClient(
        MODEL_PATH,
        daemon_bin=daemon_bin,
        backend="xdna2",
        xdna_elf=XDNA_ELF,
        hal_so=HAL_SO,
        nc16_path=NC16_PATH,
        return_hidden=True,
        renice=False,
    )
    results = {}
    try:
        t_start0 = time.perf_counter()
        info = client.start()
        init_s = time.perf_counter() - t_start0
        pid = client.pid
        assert pid and info.get("backend") == "xdna2"
        assert info.get("kfd_open") == "0" and info.get("accel_open") == "1"

        kfd_fds, accel_fds = _scan_proc_fds(pid)
        assert len(kfd_fds) == 0, f"FORBIDDEN /dev/kfd open in daemon: {kfd_fds}"
        assert len(accel_fds) >= 1, f"expected /dev/accel/accel0 open in daemon, got {accel_fds}"
        rss_mib = (_proc_status_kib(pid, "VmRSS") or 0) / 1024.0
        hwm_mib = (_proc_status_kib(pid, "VmHWM") or 0) / 1024.0
        swap_kib = _proc_status_kib(pid, "VmSwap") or 0
        print(
            f"[PASS] xdna2 daemon init in {init_s:.2f}s | pid={pid} | "
            f"VmRSS={rss_mib:.1f} MiB VmHWM={hwm_mib:.1f} MiB (<= {VMHWM_CAP_MIB:.0f}) VmSwap={swap_kib} KiB | "
            f"kfd_fds=0 accel_fds={accel_fds}"
        )
        assert hwm_mib <= VMHWM_CAP_MIB, f"VmHWM {hwm_mib:.1f} MiB > {VMHWM_CAP_MIB} MiB"
        assert swap_kib == 0, f"VmSwap {swap_kib} != 0"

        # Build realistic prompt sequence (23 context tokens: tests full chunk 0 [16 tok] + partial chunk 1 [7 tok]!)
        rng = np.random.default_rng(2026)
        ctx_len = 23
        ctx_tokens = [1 + (i * 521) % 8192 for i in range(ctx_len - 1)] + [1234]
        assert len(ctx_tokens) == ctx_len
        # Real target-scale 5-layer taps (RMS ~ 1.0 per tap, bf16 rounded)
        taps_seq = g._bf16_round_np(rng.standard_normal((ctx_len, 5, HIDDEN_DIM)).astype(np.float32) * 1.0)

        # Ingest all 23 context tokens one-by-one through daemon shm+futex (@nc16_tlwu_ingest_taps on /dev/accel/accel0!)
        # AND simultaneously in exact CPU TlwuNumpyRef!
        ref.reset_kv()
        ref.ingest_context_taps(taps_seq.reshape(ctx_len, g.FC_K), np.arange(0, ctx_len, dtype=np.int64))
        last_draft = None
        for step in range(ctx_len):
            taps_bytes = [_f32_to_bf16_bytes(taps_seq[step, t]) for t in range(5)]
            last_draft = client.propose(
                taps_bytes,
                ctx_tokens[: step + 1],
                16,
                step_id=step,
                tap_dtype="bf16",
            )
            assert last_draft.status == 0 and last_draft.n_draft == 16

        # Extract daemon's returned [16, 3072] BF16 hidden states
        h_npu_raw = client.last_hidden_bf16()
        assert len(h_npu_raw) == EXT_HIDDEN_BYTES
        h_npu = g._bf16_bytes_to_f32(h_npu_raw, (16, HIDDEN_DIM))

        # Exact CPU reference on identical real embeddings [embed(1234), 15x embed(999)]
        emb_anchor = _read_nc16_embed_row(NC16_PATH, ctx_tokens[-1])
        emb_mask = _read_nc16_embed_row(NC16_PATH, 999)
        q_real = np.vstack([emb_anchor[None, :], np.repeat(emb_mask[None, :], 15, axis=0)])
        pos = np.arange(ctx_len, ctx_len + 16, dtype=np.int64)
        h_ref = ref.forward_block(q_real, pos)

        # Parity check 1: hidden states cosine
        h_cos = _cos(h_npu, h_ref)
        tok_h_cos = [_cos(h_npu[t], h_ref[t]) for t in range(16)]

        # Parity check 2: 262,144-vocab Penumbra lm_head greedy argmax top-1 draft tokens + logits cosine
        logits_ref_s = h_ref @ w_sample_f32.T
        logits_npu_s = h_npu @ w_sample_f32.T
        logits_cos = _cos(logits_npu_s, logits_ref_s)
        tok_l_cos = [_cos(logits_npu_s[t], logits_ref_s[t]) for t in range(16)]

        top1_matches = 0
        top1_pairs = []
        for t in range(16):
            id_r, lg_r = ctypes.c_uint32(0), ctypes.c_float(0)
            id_n, lg_n = ctypes.c_uint32(0), ctypes.c_float(0)
            sv, ov, fb = ctypes.c_uint32(0), ctypes.c_uint32(0), ctypes.c_uint32(0)
            xr = np.ascontiguousarray(h_ref[t], dtype=np.float32)
            xn = np.ascontiguousarray(h_npu[t], dtype=np.float32)
            assert pen.nc16_penumbra_query_top1(
                ph, xr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 1024, 64, -1e-4,
                ctypes.byref(id_r), ctypes.byref(lg_r), ctypes.byref(sv), ctypes.byref(ov), ctypes.byref(fb),
            ) == 0
            assert pen.nc16_penumbra_query_top1(
                ph, xn.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 1024, 64, -1e-4,
                ctypes.byref(id_n), ctypes.byref(lg_n), ctypes.byref(sv), ctypes.byref(ov), ctypes.byref(fb),
            ) == 0
            ok = (id_r.value == id_n.value)
            top1_matches += int(ok)
            top1_pairs.append((t, int(id_r.value), float(lg_r.value), int(id_n.value), float(lg_n.value), ok))

        print(
            f"[PARITY ctx={ctx_len} real_embd+ingest_taps] "
            f"hidden_cos={h_cos:.6f} (min_tok={min(tok_h_cos):.6f} max_tok={max(tok_h_cos):.6f}) | "
            f"logits_cos(4096v)={logits_cos:.6f} (min_tok={min(tok_l_cos):.6f}) | "
            f"penumbra_262k_top1={top1_matches}/16"
        )
        for t, ir, lr, inpu, lnpu, ok in top1_pairs:
            print(f"  tok {t:2d}: h_cos={tok_h_cos[t]:.6f} l_cos={tok_l_cos[t]:.6f} ref={ir:6d}({lr:7.3f}) npu={inpu:6d}({lnpu:7.3f}) {'MATCH' if ok else 'DIFF'}")

        results["parity_ctx23"] = {
            "hidden_cos": h_cos,
            "logits_cos": logits_cos,
            "top1_matches": top1_matches,
            "min_tok_h_cos": min(tok_h_cos),
            "min_tok_l_cos": min(tok_l_cos),
        }

        # Parity check 3: ctx=0 (c0 bucket) on real embeddings
        ref.reset_kv()
        dummy_tap = [bytes(Bf16TapBytes)]
        d0 = client.propose(dummy_tap, [], 16, step_id=0, tap_dtype="bf16")
        assert d0.status == 0 and d0.n_draft == 16
        h_npu0 = g._bf16_bytes_to_f32(client.last_hidden_bf16(), (16, HIDDEN_DIM))
        emb_bos = _read_nc16_embed_row(NC16_PATH, 1)
        q0 = np.vstack([emb_bos[None, :], np.repeat(emb_mask[None, :], 15, axis=0)])
        h_ref0 = ref.forward_block(q0, np.arange(0, 16, dtype=np.int64))
        h_cos0 = _cos(h_npu0, h_ref0)
        l_cos0 = _cos(h_npu0 @ w_sample_f32.T, h_ref0 @ w_sample_f32.T)
        top1_c0 = 0
        for t in range(16):
            id_r, lg_r = ctypes.c_uint32(0), ctypes.c_float(0)
            id_n, lg_n = ctypes.c_uint32(0), ctypes.c_float(0)
            sv, ov, fb = ctypes.c_uint32(0), ctypes.c_uint32(0), ctypes.c_uint32(0)
            xr = np.ascontiguousarray(h_ref0[t], dtype=np.float32)
            xn = np.ascontiguousarray(h_npu0[t], dtype=np.float32)
            assert pen.nc16_penumbra_query_top1(ph, xr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 1024, 64, -1e-4, ctypes.byref(id_r), ctypes.byref(lg_r), ctypes.byref(sv), ctypes.byref(ov), ctypes.byref(fb)) == 0
            assert pen.nc16_penumbra_query_top1(ph, xn.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 1024, 64, -1e-4, ctypes.byref(id_n), ctypes.byref(lg_n), ctypes.byref(sv), ctypes.byref(ov), ctypes.byref(fb)) == 0
            top1_c0 += int(id_r.value == id_n.value)
        print(f"[PARITY ctx=0 c0] hidden_cos={h_cos0:.6f} | logits_cos={l_cos0:.6f} | penumbra_262k_top1={top1_c0}/16")
        results["parity_ctx0"] = {"hidden_cos": h_cos0, "logits_cos": l_cos0, "top1_matches": top1_c0}

        # Latency benchmark: 100 consecutive propose() calls end-to-end across c0, c64(ctx=23), AND c256(ctx=70)!
        taps_70 = g._bf16_round_np(rng.standard_normal((70, 5, HIDDEN_DIM)).astype(np.float32) * 1.0)
        ctx_tokens_70 = [1 + (i * 521) % 8192 for i in range(69)] + [1234]
        for label, setup_ctx in [("c0(ctx=0)", 0), ("c64(ctx=23)", ctx_len), ("c256(ctx=70)", 70)]:
            if setup_ctx == 0:
                d = client.propose(dummy_tap, [], 16, step_id=0, tap_dtype="bf16")
                assert d.status == 0
                bench_ctx = []
            elif setup_ctx == ctx_len:
                for step in range(ctx_len):
                    taps_bytes = [_f32_to_bf16_bytes(taps_seq[step, t]) for t in range(5)]
                    d = client.propose(taps_bytes, ctx_tokens[: step + 1], 16, step_id=step, tap_dtype="bf16")
                    assert d.status == 0
                bench_ctx = ctx_tokens
            else:
                for step in range(70):
                    taps_bytes = [_f32_to_bf16_bytes(taps_70[step, t]) for t in range(5)]
                    d = client.propose(taps_bytes, ctx_tokens_70[: step + 1], 16, step_id=step, tap_dtype="bf16")
                    assert d.status == 0
                bench_ctx = ctx_tokens_70
            # Warmup 5
            for w in range(5):
                d = client.propose(dummy_tap, bench_ctx, 16, step_id=100 + w, tap_dtype="bf16")
                assert d.status == 0
            ipc_ms, daemon_ms = [], []
            for i in range(100):
                d = client.propose(dummy_tap, bench_ctx, 16, step_id=1000 + i, tap_dtype="bf16")
                assert d.status == 0 and d.n_draft == 16
                ipc_ms.append(d.ipc_us / 1e3)
                daemon_ms.append(d.latency_us / 1e3)
            ipc_ms.sort()
            daemon_ms.sort()
            p50 = _pct(ipc_ms, 0.50)
            p95 = _pct(ipc_ms, 0.95)
            mn = ipc_ms[0]
            bw = W_5L_MB / p50
            print(
                f"[LATENCY 100x e2e {label:12s}] min={mn:.3f}ms p50={p50:.3f}ms p95={p95:.3f}ms "
                f"(daemon_p50={_pct(daemon_ms, 0.50):.3f}ms) | W={W_5L_MB:.2f}MB | BW={bw:.2f} GB/s"
            )
            results[f"lat_{label}"] = {"min_ms": mn, "p50_ms": p50, "p95_ms": p95, "bw_gbs": bw}

        # Exact XDNA2 BO allocation accounting (bytes allocated in Xdna2LoomBackend::Init)
        bo_bytes = (
            g.H_BUF_BYTES + 3 * g.SCRATCH_BYTES + 60 * g.A_TILE_BYTES + 6144
            + g.INGEST_KV_OUT_BYTES + g.W_INGEST_TOTAL_BYTES
            + g.N_LAYERS * (g.W_LAYER_TOTAL_BYTES + g.AUX_LAYER_BYTES + g.CTX_KV_LAYER_BYTES)
        )
        bo_mib = bo_bytes / (1024.0 * 1024.0)

        # Re-check daemon VmHWM, VmSwap, and FD hygiene after 300+ live NPU dispatches!
        hwm_after = (_proc_status_kib(pid, "VmHWM") or 0) / 1024.0
        rss_after = (_proc_status_kib(pid, "VmRSS") or 0) / 1024.0
        swap_after = _proc_status_kib(pid, "VmSwap") or 0
        kfd_after, accel_after = _scan_proc_fds(pid)
        assert len(kfd_after) == 0, f"/dev/kfd leaked: {kfd_after}"
        total_mib = hwm_after + bo_mib
        assert total_mib <= VMHWM_CAP_MIB, f"post-run VmHWM+BOs {total_mib:.1f} MiB > {VMHWM_CAP_MIB} MiB"
        assert swap_after == 0, f"post-run VmSwap {swap_after} != 0"
        print(
            f"[PASS] post-300-propose hygiene: VmRSS={rss_after:.1f} MiB VmHWM={hwm_after:.1f} MiB "
            f"+ BOs={bo_mib:.1f} MiB = {total_mib:.1f} MiB (<= {VMHWM_CAP_MIB:.0f}) VmSwap=0 kfd_open=0"
        )
        results["daemon_vmhwm_mib"] = hwm_after
        results["daemon_vmrss_mib"] = rss_after
        results["bo_mib"] = bo_mib

        rc, out, err = client.shutdown()
        assert rc == 0, f"shutdown rc={rc} stderr={err}"
        assert "TLWU_DAEMON_BYE" in out, f"missing BYE: {out!r}"
        print(f"[PASS] graceful shutdown: {out.strip()}")
    finally:
        client.close()
        pen.nc16_penumbra_destroy(ph)
        ref.close()

    return results


def test_pdeathsig_and_release() -> None:
    """Verify PR_SET_PDEATHSIG(SIGTERM) reaps xdna2 daemon and releases /dev/accel/accel0."""
    helper = (
        "import os, sys, time\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from engine.tlwu_daemon_client import TlwuDaemonClient\n"
        f"c = TlwuDaemonClient({MODEL_PATH!r}, backend='xdna2', xdna_elf={XDNA_ELF!r}, hal_so={HAL_SO!r}, renice=False)\n"
        "info = c.start()\n"
        "print(info['pid'], flush=True)\n"
        "time.sleep(30)\n"
    )
    env = dict(os.environ, HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
    p = subprocess.Popen([sys.executable, "-c", helper], stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, text=True)
    line = p.stdout.readline().strip()
    assert line.isdigit(), f"helper failed to start daemon: {line!r} err={p.stderr.read()}"
    daemon_pid = int(line)
    # Abruptly SIGKILL parent helper so cleanup handlers CANNOT run; PDEATHSIG must reap daemon!
    os.kill(p.pid, signal.SIGKILL)
    p.wait(timeout=5)
    deadline = time.monotonic() + 5.0
    alive = True
    while time.monotonic() < deadline:
        if not os.path.exists(f"/proc/{daemon_pid}"):
            alive = False
            break
        time.sleep(0.05)
    assert not alive, f"orphan xdna2 daemon pid={daemon_pid} survived parent SIGKILL!"
    holders = _accel0_holders()
    strays = _stray_daemons()
    assert len(holders) == 0, f"/dev/accel/accel0 still held: {holders}"
    assert len(strays) == 0, f"stray nc16_tlwu_daemon procs: {strays}"
    print(f"[PASS] PR_SET_PDEATHSIG: xdna2 daemon pid={daemon_pid} auto-reaped; /dev/accel/accel0 holders=0; stray_daemons=0")


def main() -> int:
    res = test_live_parity_and_latency()
    test_pdeathsig_and_release()
    # Assert strict real-.nc16-embedding parity gates (embed(999) has rms=2.9e-5;
    # 1-kernel megakernel beats the 2-kernel baseline on both ctx=23 and ctx=0!).
    assert res["parity_ctx23"]["hidden_cos"] >= 0.995, f"ctx=23 hidden_cos {res['parity_ctx23']['hidden_cos']:.6f} < 0.995"
    assert res["parity_ctx23"]["logits_cos"] >= 0.998, f"ctx=23 logits_cos {res['parity_ctx23']['logits_cos']:.6f} < 0.998"
    assert res["parity_ctx23"]["top1_matches"] >= 12, f"ctx=23 top1_matches {res['parity_ctx23']['top1_matches']}/16 < 12"
    assert res["parity_ctx0"]["hidden_cos"] >= 0.992, f"ctx=0 hidden_cos {res['parity_ctx0']['hidden_cos']:.6f} < 0.992"
    assert res["parity_ctx0"]["logits_cos"] >= 0.996, f"ctx=0 logits_cos {res['parity_ctx0']['logits_cos']:.6f} < 0.996"
    print("\nALL LIVE XDNA2 SILICON CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
