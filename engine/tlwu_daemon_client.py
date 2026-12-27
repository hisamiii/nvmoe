#!/usr/bin/env python3
"""Stdlib-only Python client for the FD-isolated TLWU NPU drafter daemon (#1030).

ZERO torch, ZERO numpy: only os / mmap / struct / subprocess / ctypes /
select / platform from the standard library. Spawns `nc16_tlwu_daemon`
(runtime/tlwu_daemon_main.cc) with a memfd-backed TlwuShmRing passed via
pass_fds, then exchanges propose() requests over the lock-free shm+futex
protocol (see runtime/tlwu_npu_daemon.h for the wire layout).

The daemon child is CPU-only by construction: it never opens /dev/kfd or
/dev/accel/accel0 (it aborts if such an fd is present), arms
PR_SET_PDEATHSIG(SIGTERM) so a parent crash cannot leak an orphan, and this
client always tears the child down on close()/context-manager exit (plus an
atexit safety net).

Layout constants below mirror the C++ static_asserts in
runtime/tlwu_npu_daemon.h exactly; the daemon prints shm_bytes in its
TLWU_DAEMON_READY line and start() asserts it matches SHM_BYTES, so any
drift fails loudly instead of corrupting the ring.
"""

from __future__ import annotations

import atexit
import ctypes
import ctypes.util
import errno
import mmap
import os
import platform
import select
import shutil
import struct
import subprocess
import sys
import time
import weakref
from collections import namedtuple
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Wire layout (mirrors runtime/tlwu_npu_daemon.h, verified by static_asserts)
# ---------------------------------------------------------------------------

SHM_MAGIC = 0x544C5755  # "TLWU" little-endian
SHM_VERSION = 1

HIDDEN_DIM = 3072
FFN_DIM = 6144
NUM_QUERY_HEADS = 16
NUM_KV_HEADS = 2
VOCAB_SIZE = 262144

MAX_TAPS = 8
MAX_CTX_TOKENS = 4096
MAX_DRAFT_K = 16
TAP_AREA_BYTES = MAX_TAPS * HIDDEN_DIM * 4  # worst case f32: 98,304 B

OFF_MAGIC = 0
OFF_VERSION = 4
OFF_REQ_SEQ = 8
OFF_RESP_SEQ = 12
OFF_SHUTDOWN = 16
OFF_STATUS = 20
OFF_STEP_ID = 24
OFF_N_TAPS = 28
OFF_N_CTX = 32
OFF_MAX_DRAFT_K = 36
OFF_SEED = 40
OFF_TAP_DTYPE = 44
OFF_TEMPERATURE = 48
OFF_LATENCY_US = 52
OFF_N_DRAFT = 56
OFF_DRAFT_TOKENS = 64
OFF_DRAFT_CONF = 128
OFF_CTX_TOKENS = 192
OFF_TAP_HIDDEN = 16576
SHM_BYTES = OFF_TAP_HIDDEN + TAP_AREA_BYTES  # 114,880 B == sizeof(TlwuShmRing)
EXT_HIDDEN_BYTES = MAX_DRAFT_K * HIDDEN_DIM * 2  # 98,304 B ([16, 3072] BF16)
SHM_EXT_BYTES = SHM_BYTES + EXT_HIDDEN_BYTES     # 213,184 B

STATUS_OK = 0
STATUS_BAD_REQUEST = 1
STATUS_BACKEND_ERROR = 2

TAP_DTYPE_BF16 = 0
TAP_DTYPE_F32 = 1

Bf16TapBytes = HIDDEN_DIM * 2  # 6,144 B per tap
F32TapBytes = HIDDEN_DIM * 4  # 12,288 B per tap

TlwuDraft = namedtuple(
    "TlwuDraft",
    "tokens confs latency_us status ipc_us total_us n_draft",
)

# ---------------------------------------------------------------------------
# futex(2) via ctypes (stdlib only)
# ---------------------------------------------------------------------------

_libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
_libc.syscall.restype = ctypes.c_long

_SYS_FUTEX = {"x86_64": 202, "aarch64": 98, "riscv64": 98}.get(platform.machine(), 202)
_FUTEX_WAIT = 0
_FUTEX_WAKE = 1
# NOTE: deliberately NOT using FUTEX_PRIVATE_FLAG. The ring is a memfd
# MAP_SHARED mapping shared across processes; private futexes are keyed
# per-mm and would never match between this client and the daemon child.
# Non-private ops key on the shared inode+page offset, which is what we need.


class _Timespec(ctypes.Structure):
    _fields_ = [("tv_sec", ctypes.c_long), ("tv_nsec", ctypes.c_long)]


def _futex_wait(addr: int, val: int, timeout_s: float) -> None:
    """Blocks until *addr != val or the relative timeout expires."""
    if timeout_s <= 0:
        return
    ts = _Timespec(int(timeout_s), int((timeout_s - int(timeout_s)) * 1e9))
    r = _libc.syscall(
        ctypes.c_long(_SYS_FUTEX),
        ctypes.c_void_p(addr),
        ctypes.c_int(_FUTEX_WAIT),
        ctypes.c_uint(val),
        ctypes.byref(ts),
        ctypes.c_void_p(None),
        ctypes.c_uint(0),
    )
    if r != 0:
        e = ctypes.get_errno()
        if e in (errno.EAGAIN, errno.EINTR, errno.ETIMEDOUT):
            return
        raise OSError(e, "futex wait failed")


def _futex_wake(addr: int, count: int = 1) -> int:
    r = _libc.syscall(
        ctypes.c_long(_SYS_FUTEX),
        ctypes.c_void_p(addr),
        ctypes.c_int(_FUTEX_WAKE),
        ctypes.c_int(count),
        ctypes.c_void_p(None),
        ctypes.c_void_p(None),
        ctypes.c_uint(0),
    )
    if r < 0:
        raise OSError(ctypes.get_errno(), "futex wake failed")
    return int(r)


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


def find_daemon_bin() -> str | None:
    """Locates the built nc16_tlwu_daemon binary (env override first)."""
    candidates = [
        os.environ.get("NC16_TLWU_DAEMON_BIN"),
        str(ROOT / "runtime" / "build" / "nc16_tlwu_daemon"),
        str(ROOT / "runtime" / "build-tlwu" / "nc16_tlwu_daemon"),
        shutil.which("nc16_tlwu_daemon"),
    ]
    for c in candidates:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


def default_model_path() -> str:
    """Resolves models/dflash2-tlwu/dflash2_tlwu_q3.bin (env override first)."""
    candidates = [
        os.environ.get("NC16_TLWU_MODEL_BIN"),
        str(ROOT / "models" / "dflash2-tlwu" / "dflash2_tlwu_q3.bin"),
        "/home/q/Development/Projects/nemochonk-16g/models/dflash2-tlwu/dflash2_tlwu_q3.bin",
    ]
    for c in candidates:
        if c and os.path.isfile(c):
            return c
    raise FileNotFoundError("dflash2_tlwu_q3.bin not found; set NC16_TLWU_MODEL_BIN")


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

_live_clients: weakref.WeakSet["TlwuDaemonClient"] = weakref.WeakSet()


def _renice_child() -> None:
    try:
        os.setpriority(os.PRIO_PROCESS, 0, 19)
    except OSError:
        pass


class TlwuDaemonClient:
    """Owns one nc16_tlwu_daemon child plus its memfd shm ring.

    Usage:
        with TlwuDaemonClient(model_path) as c:
            draft = c.propose(taps, ctx_tokens, k)
    """

    def __init__(
        self,
        model_path: str,
        daemon_bin: str | None = None,
        *,
        backend: str = "cpu_stub",
        xdna_elf: str | None = None,
        hal_so: str | None = None,
        nc16_path: str | None = None,
        mask_token_id: int = 999,
        return_hidden: bool = False,
        touch_payload: bool = False,
        strict: bool = True,
        ready_timeout_s: float = 60.0,
        renice: bool = True,
    ):
        self.model_path = model_path
        self.daemon_bin = daemon_bin or find_daemon_bin()
        if not self.daemon_bin:
            raise FileNotFoundError(
                "nc16_tlwu_daemon not found; build it (cmake --build runtime/build "
                "--target nc16_tlwu_daemon) or set NC16_TLWU_DAEMON_BIN"
            )
        self.backend = backend
        self.xdna_elf = xdna_elf
        self.hal_so = hal_so
        self.nc16_path = nc16_path
        self.mask_token_id = mask_token_id
        self.return_hidden = return_hidden
        self.touch_payload = touch_payload
        self.strict = strict
        self.ready_timeout_s = ready_timeout_s
        self.renice = renice
        self._shm_size = SHM_EXT_BYTES if return_hidden else SHM_BYTES

        self._fd: int | None = None
        self._mm: mmap.mmap | None = None
        self._proc: subprocess.Popen | None = None
        self._req_word: ctypes.c_uint32 | None = None
        self._resp_word: ctypes.c_uint32 | None = None
        self._req_addr = 0
        self._resp_addr = 0
        self._ready: dict | None = None
        self._closed = False
        self._step_counter = 0

    # -- lifecycle ----------------------------------------------------------

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc else None

    @property
    def ready_info(self) -> dict | None:
        return self._ready

    def start(self) -> dict:
        if self._proc is not None:
            raise RuntimeError("client already started")
        self._fd = os.memfd_create("nc16-tlwu-shm", flags=0)
        os.ftruncate(self._fd, self._shm_size)
        self._mm = mmap.mmap(
            self._fd, self._shm_size, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE
        )
        struct.pack_into("<II", self._mm, OFF_MAGIC, SHM_MAGIC, SHM_VERSION)
        # Keep the ctypes views alive for the lifetime of the mapping.
        self._req_word = ctypes.c_uint32.from_buffer(self._mm, OFF_REQ_SEQ)
        self._resp_word = ctypes.c_uint32.from_buffer(self._mm, OFF_RESP_SEQ)
        self._req_addr = ctypes.addressof(self._req_word)
        self._resp_addr = ctypes.addressof(self._resp_word)

        cmd = [
            self.daemon_bin,
            "--model", self.model_path,
            "--shm-fd", str(self._fd),
            "--backend", self.backend,
        ]
        if self.xdna_elf:
            cmd += ["--xdna-elf", self.xdna_elf]
        if self.hal_so:
            cmd += ["--hal-so", self.hal_so]
        if self.nc16_path:
            cmd += ["--nc16", self.nc16_path]
        if self.mask_token_id != 999:
            cmd += ["--mask-token-id", str(self.mask_token_id)]
        if self.touch_payload:
            cmd.append("--touch-payload")
        if not self.strict:
            cmd.append("--no-strict")
        env = dict(os.environ)
        env.update(
            HIP_VISIBLE_DEVICES="",
            ROCR_VISIBLE_DEVICES="",
            OMP_NUM_THREADS="1",
        )
        self._proc = subprocess.Popen(
            cmd,
            pass_fds=(self._fd,),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            preexec_fn=_renice_child if self.renice else None,
        )
        self._ready = self._await_ready()
        _live_clients.add(self)
        return self._ready

    def _await_ready(self) -> dict:
        assert self._proc is not None and self._proc.stdout is not None
        deadline = time.monotonic() + self.ready_timeout_s
        line = b""
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                err = self._proc.stderr.read().decode(errors="replace") if self._proc.stderr else ""
                raise RuntimeError(
                    f"daemon exited early rc={self._proc.returncode}: {err.strip()}"
                )
            r, _, _ = select.select([self._proc.stdout], [], [], 0.5)
            if not r:
                continue
            line = self._proc.stdout.readline()
            if line:
                break
        if not line:
            self.close()
            raise TimeoutError("daemon did not print TLWU_DAEMON_READY in time")
        text = line.decode(errors="replace").strip()
        if not text.startswith("TLWU_DAEMON_READY"):
            self.close()
            raise RuntimeError(f"unexpected daemon greeting: {text!r}")
        info = {"raw": text}
        for tok in text.split()[1:]:
            if "=" in tok:
                k, v = tok.split("=", 1)
                info[k] = v
        for key in ("pid", "params", "tensors", "payload_bytes", "dir_len", "total_bytes", "shm_bytes"):
            if key in info:
                info[key] = int(info[key])
        if info.get("shm_bytes") != SHM_BYTES:
            self.close()
            raise RuntimeError(
                f"shm layout drift: daemon shm_bytes={info.get('shm_bytes')} != client {SHM_BYTES}"
            )
        if info.get("kfd_open") != "0":
            self.close()
            raise RuntimeError("daemon reports /dev/kfd open")
        if self.backend == "cpu_stub" and info.get("accel_open") != "0":
            self.close()
            raise RuntimeError("cpu_stub daemon reports /dev/accel open")
        if self.backend == "xdna2" and info.get("accel_open") != "1":
            self.close()
            raise RuntimeError("xdna2 daemon did not open /dev/accel/accel0")
        return info

    def last_hidden_bf16(self) -> bytes:
        """Returns the raw [16, 3072] BF16 (98,304 B) hidden states from the
        most recent propose() call when constructed with return_hidden=True."""
        if not self.return_hidden or self._mm is None:
            raise RuntimeError("client not started with return_hidden=True")
        return bytes(self._mm[SHM_BYTES : SHM_BYTES + EXT_HIDDEN_BYTES])

    def close(self) -> None:
        """Graceful teardown: shutdown_flag + req_seq bump + futex wake, then
        wait/terminate/kill fallbacks. Idempotent."""
        if self._closed:
            return
        self._closed = True
        _live_clients.discard(self)
        proc = self._proc
        if proc is not None and proc.poll() is None and self._mm is not None:
            try:
                struct.pack_into("<I", self._mm, OFF_SHUTDOWN, 1)
                req = struct.unpack_from("<I", self._mm, OFF_REQ_SEQ)[0]
                struct.pack_into("<I", self._mm, OFF_REQ_SEQ, (req + 1) & 0xFFFFFFFF)
                _futex_wake(self._req_addr, 1)
            except (OSError, ValueError):
                pass
        if proc is not None:
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3.0)
            # Drain pipes so the child never blocks on a full pipe.
            try:
                if proc.stdout:
                    proc.stdout.read()
                if proc.stderr:
                    proc.stderr.read()
            except (OSError, ValueError):
                pass
        self._proc = None
        if self._mm is not None:
            # Release ctypes buffer exports before closing the mmap.
            self._req_word = None
            self._resp_word = None
            try:
                self._mm.close()
            except BufferError:
                pass
            self._mm = None
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None

    def __enter__(self) -> "TlwuDaemonClient":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- IPC ----------------------------------------------------------------

    def propose(
        self,
        tap_hidden,
        context_tokens,
        max_draft_k: int,
        *,
        step_id: int | None = None,
        seed: int = 0,
        temperature: float = 1.0,
        tap_dtype: str = "bf16",
        timeout_s: float = 5.0,
    ) -> TlwuDraft:
        """One shm+futex round trip.

        tap_hidden: sequence of n_taps (<= 8) per-tap hidden states; each item
            is a bytes-like of 6,144 B (bf16, tap_dtype="bf16") or a sequence
            of 3,072 floats (tap_dtype="f32").
        context_tokens: sequence of <= 4,096 token ids.
        max_draft_k: 1..16 draft tokens requested.
        Returns TlwuDraft; ipc_us is the pure wake->response latency, total_us
        includes the Python-side packing.
        """
        if self._proc is None or self._mm is None:
            raise RuntimeError("client not started")
        if self._proc.poll() is not None:
            raise RuntimeError(f"daemon died rc={self._proc.returncode}")
        mm = self._mm

        n_taps = len(tap_hidden)
        n_ctx = len(context_tokens)
        if not (1 <= n_taps <= MAX_TAPS):
            raise ValueError(f"n_taps {n_taps} outside 1..{MAX_TAPS}")
        if not (0 <= n_ctx <= MAX_CTX_TOKENS):
            raise ValueError(f"n_ctx {n_ctx} outside 0..{MAX_CTX_TOKENS}")
        if not (1 <= max_draft_k <= MAX_DRAFT_K):
            raise ValueError(f"max_draft_k {max_draft_k} outside 1..{MAX_DRAFT_K}")
        if tap_dtype == "bf16":
            dtype_code = TAP_DTYPE_BF16
            tap_len = Bf16TapBytes
        elif tap_dtype == "f32":
            dtype_code = TAP_DTYPE_F32
            tap_len = F32TapBytes
        else:
            raise ValueError(f"bad tap_dtype {tap_dtype!r}")
        if step_id is None:
            step_id = self._step_counter
            self._step_counter += 1

        t_pack0 = time.perf_counter_ns()
        # Request payload areas.
        if n_ctx:
            struct.pack_into(f"<{n_ctx}I", mm, OFF_CTX_TOKENS, *context_tokens)
        off = OFF_TAP_HIDDEN
        for tap in tap_hidden:
            if dtype_code == TAP_DTYPE_BF16:
                b = bytes(tap)
                if len(b) != tap_len:
                    raise ValueError(f"bf16 tap must be {tap_len} B, got {len(b)}")
                mm[off : off + tap_len] = b
            else:
                vals = list(tap)
                if len(vals) != HIDDEN_DIM:
                    raise ValueError(f"f32 tap must have {HIDDEN_DIM} floats, got {len(vals)}")
                struct.pack_into(f"<{HIDDEN_DIM}f", mm, off, *vals)
            off += tap_len
        # Control fields (single-threaded client; x86-64 TSO keeps the store
        # order, and the daemon acquires req_seq before reading these).
        struct.pack_into(
            "<6I", mm, OFF_STEP_ID, step_id & 0xFFFFFFFF, n_taps, n_ctx, max_draft_k,
            seed & 0xFFFFFFFF, dtype_code,
        )
        struct.pack_into("<f", mm, OFF_TEMPERATURE, temperature)

        old_resp = struct.unpack_from("<I", mm, OFF_RESP_SEQ)[0]
        req = (struct.unpack_from("<I", mm, OFF_REQ_SEQ)[0] + 1) & 0xFFFFFFFF
        struct.pack_into("<I", mm, OFF_REQ_SEQ, req)
        t0 = time.perf_counter_ns()
        _futex_wake(self._req_addr, 1)

        deadline = t0 + int(timeout_s * 1e9)
        while True:
            cur = struct.unpack_from("<I", mm, OFF_RESP_SEQ)[0]
            if cur != old_resp:
                break
            now = time.perf_counter_ns()
            if now >= deadline:
                raise TimeoutError("daemon did not answer the propose request")
            _futex_wait(self._resp_addr, old_resp, (deadline - now) / 1e9)
        t1 = time.perf_counter_ns()

        status = struct.unpack_from("<I", mm, OFF_STATUS)[0]
        n_draft = struct.unpack_from("<I", mm, OFF_N_DRAFT)[0]
        latency_us = struct.unpack_from("<I", mm, OFF_LATENCY_US)[0]
        n = min(n_draft, MAX_DRAFT_K)
        tokens = struct.unpack_from(f"<{MAX_DRAFT_K}i", mm, OFF_DRAFT_TOKENS)[:n]
        confs = struct.unpack_from(f"<{MAX_DRAFT_K}f", mm, OFF_DRAFT_CONF)[:n]
        return TlwuDraft(
            tokens=tokens,
            confs=confs,
            latency_us=latency_us,
            status=status,
            ipc_us=(t1 - t0) / 1e3,
            total_us=(t1 - t_pack0) / 1e3,
            n_draft=n_draft,
        )


    def shutdown(self, timeout_s: float = 5.0) -> tuple[int | None, str, str]:
        """Graceful shutdown handshake (shutdown_flag + req_seq bump + wake),
        then wait with terminate/kill fallbacks. Returns (rc, stdout, stderr)
        and releases the mapping. Safe to call on an already-dead daemon."""
        proc = self._proc
        if proc is None:
            return (None, "", "")
        if proc.poll() is None and self._mm is not None:
            try:
                struct.pack_into("<I", self._mm, OFF_SHUTDOWN, 1)
                req = struct.unpack_from("<I", self._mm, OFF_REQ_SEQ)[0]
                struct.pack_into("<I", self._mm, OFF_REQ_SEQ, (req + 1) & 0xFFFFFFFF)
                _futex_wake(self._req_addr, 1)
            except (OSError, ValueError):
                pass
        try:
            rc = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                rc = proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                rc = proc.wait(timeout=3.0)
        out = proc.stdout.read().decode(errors="replace") if proc.stdout else ""
        err = proc.stderr.read().decode(errors="replace") if proc.stderr else ""
        self.close()
        return (rc, out, err)


def _atexit_cleanup() -> None:
    for c in list(_live_clients):
        try:
            c.close()
        except Exception:
            pass


atexit.register(_atexit_cleanup)


if __name__ == "__main__":
    # Tiny manual smoke: python3 engine/tlwu_daemon_client.py [model] [daemon]
    model = sys.argv[1] if len(sys.argv) > 1 else default_model_path()
    daemon = sys.argv[2] if len(sys.argv) > 2 else None
    with TlwuDaemonClient(model, daemon_bin=daemon) as client:
        info = client.ready_info or {}
        print(
            f"ready: pid={info.get('pid')} params={info.get('params')} "
            f"payload_bytes={info.get('payload_bytes')} backend={info.get('backend')}"
        )
        taps = [bytes(Bf16TapBytes)] * 2
        ctx = [1, 2, 3, 4, 5]
        d = client.propose(taps, ctx, 8, step_id=0, seed=42)
        print(
            f"draft: status={d.status} n={d.n_draft} tokens={list(d.tokens)[:8]} "
            f"ipc_us={d.ipc_us:.1f} total_us={d.total_us:.1f} latency_us={d.latency_us}"
        )
    print("closed cleanly")
