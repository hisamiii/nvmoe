#!/usr/bin/env python3
"""CPU-only verification suite for the FD-isolated TLWU NPU drafter daemon
(#1030 scaffold, root cause of #1022's 3.18 GiB PyTorch drafter spike).

100% CPU-only: never opens /dev/kfd or /dev/accel/accel0 (the daemon child
aborts if such an fd is present, and this suite independently re-scans the
child's /proc/<pid>/fd from the parent side). Stdlib only (zero torch, zero
numpy). Run with: nice -n 19 OMP_NUM_THREADS=1 python3 tests/test_tlwu_daemon_ipc.py [model.bin]

Checks:
  1. Parses the real models/dflash2-tlwu/dflash2_tlwu_q3.bin byte-exact:
     magic DF2P0001, version u32, header_len u64 == 12,388, total
     172,857,976 B = 20 + 12,388 + 172,845,568 payload, 78 tensors,
     424,834,304 params, d=3072 / ffn=6144 / 16Q / 2KV / 5 layers /
     vocab 262,144, per-tensor q3_g64 length identities, gap-free exact
     payload tiling, sha256 vs dflash2_tlwu_q3.pack.json.
  2. Measures the real daemon's VmRSS / VmHWM from /proc/<pid>/status after
     loading the full 164.84 MiB bin, both lazy (header only) and with every
     payload page forced resident (--touch-payload); asserts VmHWM
     <= 205 MiB (vs the 3.18 GiB PyTorch baseline, ~15-19x smaller).
  3. Benchmarks 1,000 shm+futex IPC round trips (p50 / p99 us), checks
     stub determinism, response sanity, client- and daemon-side request
     validation, and asserts p50 < 50 us.
  4. Verifies graceful shutdown (rc 0 + TLWU_DAEMON_BYE), SIGTERM handling,
     and PR_SET_PDEATHSIG cleanup: a helper parent that spawns the daemon
     and dies without cleanup must leave 0 orphan daemons.
  5. Final stray-process scan (must be 0) and test-process peak RSS
     <= 0.6 GiB redline check.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import resource
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.tlwu_daemon_client import (  # noqa: E402
    Bf16TapBytes,
    HIDDEN_DIM,
    MAX_CTX_TOKENS,
    MAX_DRAFT_K,
    MAX_TAPS,
    OFF_N_TAPS,
    OFF_REQ_SEQ,
    OFF_RESP_SEQ,
    OFF_STATUS,
    SHM_BYTES,
    STATUS_BAD_REQUEST,
    VOCAB_SIZE,
    TlwuDaemonClient,
    _futex_wake,
    default_model_path,
    find_daemon_bin,
)

MIB = 1024.0 * 1024.0
RSS_CAP_MIB = 205.0  # #1030 daemon budget (doc B sec 8.3 proof; doc A title says <= 220)
RSS_CAP_KIB = int(RSS_CAP_MIB * 1024)
PYTORCH_BASELINE_GIB = 3.18  # #1022 measured python loader HWM
TEST_PEAK_RSS_CAP_GIB = 0.6  # worker redline

EXPECTED_TOTAL_BYTES = 172857976
EXPECTED_DIR_LEN = 12388
EXPECTED_PAYLOAD_BYTES = 172845568
EXPECTED_PARAMS = 424834304
EXPECTED_TENSORS = 78


def _peak_rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def _proc_status_kib(pid: int, field: str) -> int | None:
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith(field + ":"):
                    return int(line.split()[1])
    except (FileNotFoundError, ProcessLookupError):
        return None
    return None


def _daemon_device_fds(pid: int) -> list[tuple[str, str]]:
    """Independent parent-side scan of the daemon's fd table."""
    bad = []
    fd_dir = f"/proc/{pid}/fd"
    try:
        fds = os.listdir(fd_dir)
    except (FileNotFoundError, PermissionError):
        return [("?", "fd dir unreadable")]
    for fd in fds:
        try:
            target = os.readlink(f"{fd_dir}/{fd}")
        except OSError:
            continue
        if target.startswith("/dev/kfd") or target.startswith("/dev/accel"):
            bad.append((fd, target))
    return bad


def _stray_daemon_pids() -> list[int]:
    pids = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/cmdline", "rb") as f:
                parts = f.read().split(b"\0")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if parts and parts[0].endswith(b"nc16_tlwu_daemon"):
            pids.append(int(entry))
    return pids


def _ensure_daemon_bin() -> str:
    bin_path = find_daemon_bin()
    if bin_path:
        return bin_path
    build_dir = ROOT / "runtime" / "build"
    env = dict(os.environ, OMP_NUM_THREADS="1")
    print(f"[build] nc16_tlwu_daemon not found; configuring {build_dir}")
    subprocess.run(
        ["cmake", "-S", str(ROOT / "runtime"), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release"],
        check=True, env=env, capture_output=True, text=True,
    )
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--target", "nc16_tlwu_daemon", "-j2"],
        check=True, env=env, capture_output=True, text=True,
    )
    bin_path = find_daemon_bin()
    if not bin_path:
        raise RuntimeError("build finished but nc16_tlwu_daemon still not found")
    return bin_path


def _pct(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    idx = min(len(sorted_vals) - 1, max(0, int(math.ceil(q * len(sorted_vals))) - 1))
    return sorted_vals[idx]


# ---------------------------------------------------------------------------
# 1. real bin parse
# ---------------------------------------------------------------------------


def test_parse_real_bin(model_path: str) -> dict:
    size = os.path.getsize(model_path)
    with open(model_path, "rb") as f:
        hdr = f.read(20)
        assert len(hdr) == 20, "header shorter than 20 B"
        magic = hdr[0:8]
        version = struct.unpack_from("<I", hdr, 8)[0]
        header_len = struct.unpack_from("<Q", hdr, 12)[0]
        assert magic == b"DF2P0001", f"bad magic {magic!r}"
        assert version == 1, f"bad version {version}"
        assert header_len == EXPECTED_DIR_LEN, f"header_len {header_len} != {EXPECTED_DIR_LEN}"
        directory = json.loads(f.read(header_len))

    payload_bytes = size - 20 - header_len
    assert size == EXPECTED_TOTAL_BYTES, f"total {size} != {EXPECTED_TOTAL_BYTES}"
    assert payload_bytes == EXPECTED_PAYLOAD_BYTES, f"payload {payload_bytes} != {EXPECTED_PAYLOAD_BYTES}"
    assert 20 + header_len + payload_bytes == size

    cfg = directory["config"]
    assert directory["version"] == 1
    assert directory["quant_scheme"] == "q3_g64"
    assert directory["ffn_dim"] == 6144
    assert cfg["hidden_size"] == 3072, "d != 3072"
    assert cfg["intermediate_size"] == 6144, "ffn != 6144"
    assert cfg["num_attention_heads"] == 16, "not 16 query heads"
    assert cfg["num_key_value_heads"] == 2, "not 2 kv heads"
    assert cfg["num_hidden_layers"] == 5
    assert cfg["head_dim"] == 128
    assert cfg["vocab_size"] == 262144

    tensors = directory["tensors"]
    assert len(tensors) == EXPECTED_TENSORS, f"n_tensors {len(tensors)} != {EXPECTED_TENSORS}"

    params = 0
    q3_params = 0
    bf16_params = 0
    ranges = []
    quant_hist = {}
    for t in tensors:
        n = math.prod(t["shape"])
        params += n
        quant_hist[t["quant"]] = quant_hist.get(t["quant"], 0) + 1
        if t["quant"] == 3:
            q3_params += n
            assert t["data_len"] == (n * 3 + 7) // 8, f"{t['name']} data_len"
            assert t["scale_len"] == ((n + 63) // 64) * 2, f"{t['name']} scale_len"
        elif t["quant"] == 0:
            bf16_params += n
            assert t["data_len"] == n * 2, f"{t['name']} data_len"
            assert t["scale_len"] == 0, f"{t['name']} scale_len"
        else:
            raise AssertionError(f"{t['name']} unknown quant {t['quant']}")
        assert t["data_off"] + t["data_len"] <= payload_bytes, f"{t['name']} data oob"
        assert t["scale_off"] + t["scale_len"] <= payload_bytes, f"{t['name']} scale oob"
        if t["data_len"]:
            ranges.append((t["data_off"], t["data_off"] + t["data_len"]))
        if t["scale_len"]:
            ranges.append((t["scale_off"], t["scale_off"] + t["scale_len"]))

    assert params == EXPECTED_PARAMS, f"params {params} != {EXPECTED_PARAMS}"
    # doc cross-checks (results/dissect_v6/06_npu_dflash2_isa.md sec 1.3)
    assert q3_params == 424673280, f"q3 subtotal {q3_params}"
    assert bf16_params == 161024, f"bf16 subtotal {bf16_params}"
    assert quant_hist == {3: 46, 0: 32}, f"quant histogram {quant_hist}"
    fc = next(t for t in tensors if t["name"] == "fc.weight")
    assert math.prod(fc["shape"]) == 47185920 and fc["data_len"] == 17694720
    assert fc["scale_len"] == 1474560

    # exact gap-free tiling of the payload
    ranges.sort()
    cursor = 0
    for lo, hi in ranges:
        assert lo == cursor, f"payload gap/overlap at {cursor}..{lo}"
        cursor = hi
    assert cursor == payload_bytes, "payload not exactly covered"

    # sha256 vs pack.json (streaming, no scratch)
    pack_path = model_path.replace(".bin", ".pack.json")
    sha = hashlib.sha256()
    with open(model_path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            sha.update(chunk)
    digest = sha.hexdigest()
    sha_note = "pack.json missing, sha not cross-checked"
    if os.path.isfile(pack_path):
        with open(pack_path) as f:
            pack = json.load(f)
        assert pack["sha256"] == digest, "sha256 mismatch vs pack.json"
        assert pack["total_bytes"] == size
        assert pack["n_tensors"] == EXPECTED_TENSORS
        sha_note = f"sha256 {digest[:16]}... matches pack.json"

    print(
        f"[PASS] parse real bin: magic=DF2P0001 v=1 header_len={header_len} "
        f"total={size} B payload={payload_bytes} B tensors={len(tensors)} "
        f"params={params} (q3={q3_params} bf16={bf16_params}) d=3072 ffn=6144 16Q/2KV "
        f"tiling=exact {sha_note}"
    )
    return {
        "size": size,
        "payload_bytes": payload_bytes,
        "params": params,
        "tensors": len(tensors),
        "sha256": digest,
    }


# ---------------------------------------------------------------------------
# 2. daemon RSS
# ---------------------------------------------------------------------------


def _measure_daemon_rss(model_path: str, daemon_bin: str, touch: bool) -> dict:
    client = TlwuDaemonClient(model_path, daemon_bin=daemon_bin, touch_payload=touch)
    try:
        info = client.start()
        pid = client.pid
        assert pid and info["pid"] == pid
        assert info["params"] == EXPECTED_PARAMS
        assert info["payload_bytes"] == EXPECTED_PAYLOAD_BYTES
        assert info["kfd_open"] == "0" and info["accel_open"] == "0"
        bad = _daemon_device_fds(pid)
        assert not bad, f"daemon holds forbidden device fds: {bad}"
        # let the ready-line state settle, then sample
        time.sleep(0.2)
        rss_kib = _proc_status_kib(pid, "VmRSS")
        hwm_kib = _proc_status_kib(pid, "VmHWM")
        assert rss_kib is not None and hwm_kib is not None
        return {
            "pid": pid,
            "rss_mib": rss_kib / 1024.0,
            "hwm_mib": hwm_kib / 1024.0,
            "ready": info,
        }
    finally:
        client.close()


def test_daemon_rss(model_path: str, daemon_bin: str) -> dict:
    lazy = _measure_daemon_rss(model_path, daemon_bin, touch=False)
    full = _measure_daemon_rss(model_path, daemon_bin, touch=True)
    assert full["hwm_mib"] <= RSS_CAP_MIB, (
        f"daemon VmHWM {full['hwm_mib']:.1f} MiB exceeds {RSS_CAP_MIB} MiB cap"
    )
    ratio = PYTORCH_BASELINE_GIB * 1024.0 / full["hwm_mib"]
    print(
        f"[PASS] daemon RSS: lazy VmRSS={lazy['rss_mib']:.1f} MiB VmHWM={lazy['hwm_mib']:.1f} MiB | "
        f"full-payload-touch VmRSS={full['rss_mib']:.1f} MiB VmHWM={full['hwm_mib']:.1f} MiB "
        f"<= {RSS_CAP_MIB} MiB cap ({ratio:.1f}x smaller than the {PYTORCH_BASELINE_GIB} GiB "
        f"pytorch baseline); forbidden device fds in child = 0 (parent-side /proc scan)"
    )
    return {"lazy": lazy, "full": full, "ratio_vs_pytorch": ratio}


# ---------------------------------------------------------------------------
# 3. IPC benchmark + protocol checks
# ---------------------------------------------------------------------------


def test_ipc_bench(model_path: str, daemon_bin: str, n: int = 1000) -> dict:
    taps = [bytes((i * 7 + 3) & 0xFF for i in range(Bf16TapBytes)) for _ in range(2)]
    ctx = [(i * 13) % 1000 for i in range(32)]
    with TlwuDaemonClient(model_path, daemon_bin=daemon_bin) as client:
        for i in range(50):  # warmup
            d = client.propose(taps, ctx, 8, step_id=i, seed=7)
            assert d.status == 0 and d.n_draft == 8

        ipc_us, total_us, lat_us = [], [], []
        for i in range(n):
            d = client.propose(taps, ctx, 16, step_id=10_000 + i, seed=7, temperature=0.7)
            assert d.status == 0, f"status {d.status} at iter {i}"
            assert d.n_draft == 16
            assert all(0 <= t < VOCAB_SIZE for t in d.tokens)
            assert all(0.0 <= c <= 1.0 for c in d.confs)
            ipc_us.append(d.ipc_us)
            total_us.append(d.total_us)
            lat_us.append(d.latency_us)

        # determinism: identical request -> identical draft
        a = client.propose(taps, ctx, 8, step_id=424242, seed=99)
        b = client.propose(taps, ctx, 8, step_id=424242, seed=99)
        assert a.tokens == b.tokens and a.confs == b.confs, "stub not deterministic"
        # input sensitivity: different step_ids -> distinct drafts
        seen = set()
        for i in range(16):
            d = client.propose(taps, ctx, 8, step_id=500_000 + i, seed=99)
            seen.add(d.tokens)
        assert len(seen) > 1, "draft does not depend on step_id"

        # f32 tap path (tap_dtype="f32"), deterministic too
        f32_taps = [
            [0.001 * ((i * 31 + j) % 7) for j in range(HIDDEN_DIM)] for i in range(2)
        ]
        d = client.propose(f32_taps, ctx, 8, step_id=31337, seed=5, tap_dtype="f32")
        assert d.status == 0 and d.n_draft == 8
        d2 = client.propose(f32_taps, ctx, 8, step_id=31337, seed=5, tap_dtype="f32")
        assert d.tokens == d2.tokens, "f32 path not deterministic"

        # client-side validation
        for bad_k in (0, 17):
            try:
                client.propose(taps, ctx, bad_k)
                raise AssertionError(f"client accepted max_draft_k={bad_k}")
            except ValueError:
                pass
        try:
            client.propose(taps, list(range(MAX_CTX_TOKENS + 1)), 8)
            raise AssertionError("client accepted oversized context")
        except ValueError:
            pass
        try:
            client.propose(taps * (MAX_TAPS + 1), ctx, 8)
            raise AssertionError("client accepted too many taps")
        except ValueError:
            pass

        # daemon-side validation: craft a bad request straight in the shm
        # (bypassing client checks): n_taps = MAX_TAPS + 1 must be rejected
        # with STATUS_BAD_REQUEST and n_draft = 0, without hanging the ring.
        mm = client._mm
        old_resp = struct.unpack_from("<I", mm, OFF_RESP_SEQ)[0]
        struct.pack_into("<I", mm, OFF_N_TAPS, MAX_TAPS + 1)
        req = (struct.unpack_from("<I", mm, OFF_REQ_SEQ)[0] + 1) & 0xFFFFFFFF
        struct.pack_into("<I", mm, OFF_REQ_SEQ, req)
        _futex_wake(client._req_addr, 1)
        deadline = time.perf_counter_ns() + 5_000_000_000
        while struct.unpack_from("<I", mm, OFF_RESP_SEQ)[0] == old_resp:
            assert time.perf_counter_ns() < deadline, "daemon hung on bad request"
            time.sleep(0.001)
        status = struct.unpack_from("<I", mm, OFF_STATUS)[0]
        assert status == STATUS_BAD_REQUEST, f"daemon-side bad request status {status}"
        # ring still healthy afterwards
        d = client.propose(taps, ctx, 8, step_id=777)
        assert d.status == 0 and d.n_draft == 8

    ipc_us.sort()
    total_us.sort()
    lat_us.sort()
    p50, p99 = _pct(ipc_us, 0.50), _pct(ipc_us, 0.99)
    assert p50 < 50.0, f"ipc p50 {p50:.1f} us exceeds the sub-50 us target"
    print(
        f"[PASS] ipc bench ({n} round trips): shm+futex ipc_us p50={p50:.1f} p99={p99:.1f} "
        f"max={ipc_us[-1]:.1f} us | full propose() total_us p50={_pct(total_us, 0.50):.1f} "
        f"p99={_pct(total_us, 0.99):.1f} us | daemon backend latency_us p50={_pct(lat_us, 0.50):.1f} "
        f"p99={_pct(lat_us, 0.99):.1f} us | determinism + validation ok"
    )
    return {
        "n": n,
        "ipc_p50_us": p50,
        "ipc_p99_us": p99,
        "ipc_max_us": ipc_us[-1],
        "total_p50_us": _pct(total_us, 0.50),
        "total_p99_us": _pct(total_us, 0.99),
        "backend_p50_us": _pct(lat_us, 0.50),
    }


# ---------------------------------------------------------------------------
# 4. shutdown / SIGTERM / PR_SET_PDEATHSIG
# ---------------------------------------------------------------------------

_HELPER_SRC = r"""
import os, sys
sys.path.insert(0, sys.argv[3])
from engine.tlwu_daemon_client import TlwuDaemonClient
c = TlwuDaemonClient(sys.argv[2], daemon_bin=sys.argv[1])
c.start()
sys.stdout.write(str(c.pid) + "\n")
sys.stdout.flush()
os._exit(0)  # die with no cleanup: daemon must self-terminate via PDEATHSIG
"""


def test_shutdown_and_pdeathsig(model_path: str, daemon_bin: str) -> None:
    taps = [bytes(Bf16TapBytes)]
    ctx = [1, 2, 3]

    # (a) graceful shutdown handshake
    client = TlwuDaemonClient(model_path, daemon_bin=daemon_bin)
    client.start()
    client.propose(taps, ctx, 4, step_id=1)
    rc, out, err = client.shutdown(timeout_s=5.0)
    assert rc == 0, f"graceful shutdown rc={rc} stderr={err.strip()!r}"
    assert "TLWU_DAEMON_BYE" in out, f"missing BYE line: {out!r}"
    assert "rc=0" in out
    print(f"[PASS] graceful shutdown: rc=0, BYE line present ({out.strip().splitlines()[-1]})")

    # (b) SIGTERM mid-serve -> clean exit 0
    client = TlwuDaemonClient(model_path, daemon_bin=daemon_bin)
    client.start()
    client.propose(taps, ctx, 4, step_id=2)
    pid = client.pid
    os.kill(pid, 15)  # SIGTERM
    rc = client._proc.wait(timeout=5.0)
    assert rc == 0, f"SIGTERM exit rc={rc}"
    client.close()
    print(f"[PASS] SIGTERM mid-serve: daemon pid={pid} exited rc=0 within 5 s")

    # (c) PR_SET_PDEATHSIG: parent dies without cleanup -> no orphan
    helper = subprocess.Popen(
        [sys.executable, "-c", _HELPER_SRC, daemon_bin, model_path, str(ROOT)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    helper_out, helper_err = helper.communicate(timeout=60)
    assert helper.returncode == 0, f"helper failed: {helper_err}"
    daemon_pid = int(helper_out.strip().splitlines()[-1])
    gone_deadline = time.monotonic() + 10.0
    while time.monotonic() < gone_deadline:
        if not os.path.exists(f"/proc/{daemon_pid}"):
            break
        time.sleep(0.05)
    assert not os.path.exists(f"/proc/{daemon_pid}"), (
        f"daemon pid={daemon_pid} survived its parent's death (PDEATHSIG failed)"
    )
    strays = _stray_daemon_pids()
    assert not strays, f"orphan daemons after parent death: {strays}"
    print(
        f"[PASS] PR_SET_PDEATHSIG: parent exited without cleanup, daemon pid={daemon_pid} "
        f"self-terminated, orphan procs = 0"
    )


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> int:
    os.environ["HIP_VISIBLE_DEVICES"] = ""
    os.environ["ROCR_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"

    model_path = sys.argv[1] if len(sys.argv) > 1 else default_model_path()
    daemon_bin = _ensure_daemon_bin()
    print(f"model={model_path}")
    print(f"daemon={daemon_bin} (shm ring {SHM_BYTES} B)")
    assert not _stray_daemon_pids(), "stray daemons present before tests even started"

    failures = []
    results = {}
    for name, fn in (
        ("parse_real_bin", lambda: test_parse_real_bin(model_path)),
        ("daemon_rss", lambda: test_daemon_rss(model_path, daemon_bin)),
        ("ipc_bench", lambda: test_ipc_bench(model_path, daemon_bin, n=1000)),
        ("shutdown_pdeathsig", lambda: test_shutdown_and_pdeathsig(model_path, daemon_bin)),
    ):
        try:
            results[name] = fn()
        except Exception as e:  # noqa: BLE001
            failures.append((name, e))
            print(f"[FAIL] {name}: {type(e).__name__}: {e}")

    strays = _stray_daemon_pids()
    if strays:
        failures.append(("stray_procs", AssertionError(f"stray daemons: {strays}")))
        print(f"[FAIL] stray nc16_tlwu_daemon procs = {strays}")
    else:
        print("[PASS] stray nc16_tlwu_daemon procs = 0")

    peak = _peak_rss_gib()
    if peak > TEST_PEAK_RSS_CAP_GIB:
        failures.append(("peak_rss", AssertionError(f"test peak RSS {peak:.3f} GiB > 0.6 GiB")))
        print(f"[FAIL] test process peak RSS {peak:.3f} GiB exceeds 0.6 GiB redline")
    else:
        print(f"[PASS] test process peak RSS {peak:.3f} GiB <= 0.6 GiB redline")

    if failures:
        print(f"TLWU DAEMON IPC SUITE FAILED: {len(failures)} failing check(s): "
              + ", ".join(n for n, _ in failures))
        return 1

    rss = results["daemon_rss"]["full"]
    ipc = results["ipc_bench"]
    print(
        f"ALL TLWU DAEMON IPC TESTS PASSED! daemon VmHWM={rss['hwm_mib']:.1f} MiB "
        f"(cap {RSS_CAP_MIB} MiB, {results['daemon_rss']['ratio_vs_pytorch']:.1f}x under the "
        f"{PYTORCH_BASELINE_GIB} GiB pytorch baseline) | ipc p50={ipc['ipc_p50_us']:.1f} us "
        f"p99={ipc['ipc_p99_us']:.1f} us over {ipc['n']} round trips | stray procs = 0 | "
        f"peak_rss={peak:.3f} GiB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
