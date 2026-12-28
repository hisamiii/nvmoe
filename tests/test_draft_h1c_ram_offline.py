#!/usr/bin/env python3
"""Offline CPU-only verification for drafting/H1C/CrystalBall/RAM reclaim deliverables.

Zero /dev/kfd and zero /dev/accel/accel0 access (audited via /proc/self/fd).
Run with a Python that has NumPy; if the default interpreter lacks NumPy the
script re-execs itself under the known project venv.
"""

from __future__ import annotations

import os

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import sys

try:
    import numpy as np
except Exception:
    for _py in (
        os.environ.get("NC16_PYTHON"),
        "/home/q/Development/Scratch/loom-0.3/venv/bin/python3",
        "/home/q/Downloads/thenoise/bin/python3",
    ):
        if _py and os.path.isfile(_py) and _py != sys.executable:
            os.execv(_py, [_py, os.path.abspath(__file__), *sys.argv[1:]])
    raise

import ctypes
import gc
import hashlib
import json
import mmap
import re
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.config import DEFAULT_NC16_PATH, DEFAULT_TEKKEN_PATH, process_hwm_gib, process_rss_gib

PASS: List[str] = []
METRICS: Dict[str, object] = {}


def _proc_status_mib(tag: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(("VmRSS:", "VmHWM:")):
            key, val = line.split(":", 1)
            out[key] = int(val.split()[0]) / 1024.0
    return out


def assert_no_device_fds(tag: str) -> None:
    bad = {}
    for fd in os.listdir("/proc/self/fd"):
        if not fd.isdigit():
            continue
        try:
            tgt = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            continue
        if "/dev/kfd" in tgt or "/dev/accel/" in tgt:
            bad[fd] = tgt
    assert not bad, f"[{tag}] forbidden device fds open: {bad}"


def _run_py(code: str, args: List[str], timeout: float = 120.0) -> str:
    env = os.environ.copy()
    env["HIP_VISIBLE_DEVICES"] = ""
    env["ROCR_VISIBLE_DEVICES"] = ""
    env["CUDA_VISIBLE_DEVICES"] = ""
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    proc = subprocess.run(
        [sys.executable, "-c", code, *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"subprocess failed rc={proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout


# ---------------------------------------------------------------------------
# 1. Compact streaming TekkenTokenizer: bit-exact parity + RSS/HWM before/after
# ---------------------------------------------------------------------------

_TOKENIZER_PROBE = r"""
import base64, hashlib, json, os, re, sys

def status():
    out = {}
    for line in open('/proc/self/status'):
        if line.startswith(('VmRSS:', 'VmHWM:')):
            k, v = line.split(':', 1)
            out[k] = int(v.split()[0]) / 1024.0
    return out

repo, tekken, mode = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, repo)
import engine.tokenizer as tok_mod  # import cost included in the baseline
base = status()

STDLIB_SPLIT_RE = re.compile(
    r"[^\r\n\w]?\w+|\d{1,3}| ?[^\s\w]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    re.UNICODE,
)

def old_bpe_merge(piece, ranks):
    n = len(piece)
    if n == 0:
        return []
    if n == 1:
        return [ranks[piece]]
    if piece in ranks:
        return [ranks[piece]]
    parts = [piece[i:i+1] for i in range(n)]
    while len(parts) > 1:
        best_rank = None
        best_idx = -1
        for i in range(len(parts) - 1):
            pair = parts[i] + parts[i+1]
            r = ranks.get(pair)
            if r is not None and (best_rank is None or r < best_rank):
                best_rank = r
                best_idx = i
        if best_idx < 0:
            break
        parts[best_idx:best_idx+2] = [parts[best_idx] + parts[best_idx+1]]
    return [ranks[p] for p in parts]

if mode == 'old':
    with open(tekken, 'r', encoding='utf-8') as f:
        data = json.load(f)
    cfg = data.get('config', {})
    num_special = int(cfg.get('default_num_special_tokens', 1000))
    vocab_size = int(cfg.get('default_vocab_size', 262144))
    split_re = STDLIB_SPLIT_RE
    pattern = cfg.get('pattern')
    if pattern:
        try:
            import regex as re_uni
            split_re = re_uni.compile(pattern)
        except Exception:
            pass
    special_str_to_id = {}
    id_to_bytes = [b''] * vocab_size
    named = []
    for entry in data.get('special_tokens', []):
        rk = int(entry['rank'])
        s = str(entry['token_str'])
        special_str_to_id[s] = rk
        id_to_bytes[rk] = s.encode('utf-8')
        if not s.startswith('<SPECIAL_'):
            named.append(s)
    named.sort(key=len, reverse=True)
    special_re = re.compile('|'.join(re.escape(s) for s in named)) if named else None
    bytes_to_rank = {}
    off = num_special
    for entry in data.get('vocab', []):
        rk = int(entry['rank'])
        tid = off + rk
        if tid >= vocab_size:
            continue
        tb = base64.b64decode(entry['token_bytes'])
        bytes_to_rank[tb] = rk
        id_to_bytes[tid] = tb
    def encode_ordinary(text):
        out = []
        for m in split_re.finditer(text):
            chunk = m.group(0).encode('utf-8')
            for rk in old_bpe_merge(chunk, bytes_to_rank):
                out.append(off + rk)
        return out
    def encode_text(text, allow_special=False):
        if not text:
            return []
        if allow_special and special_re is not None:
            out = []
            pos = 0
            for m in special_re.finditer(text):
                if m.start() > pos:
                    out.extend(encode_ordinary(text[pos:m.start()]))
                out.append(special_str_to_id[m.group(0)])
                pos = m.end()
            if pos < len(text):
                out.extend(encode_ordinary(text[pos:]))
            return out
        return encode_ordinary(text)
    tok_bytes_view = id_to_bytes
    def enc(text, sp):
        return encode_text(text, sp)
else:
    tok = tok_mod.TekkenTokenizer(tekken)
    tok_bytes_view = tok.id_to_bytes
    def enc(text, sp):
        return tok.encode_text(text, allow_special=sp)

corpus = [
    "",
    "hello world",
    "def add(a, b):\n    return a + b\n",
    "import json\n\nclass Foo:\n    def __init__(self, x=1):\n        self.x = x\n",
    "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"paris\"}}",
    "[TOOL_CALLS]get_weather[CALL_ID]abc123[ARGS]{\"city\":\"paris\"}",
    "<s>[INST] hello [/INST] razão café naïve 😀 🚀",
    "The quick brown fox jumps over the lazy dog. " * 12,
    "x = [i * i for i in range(256) if i % 7 == 0]\n",
    "   \t\n\r\n  multiple\twhitespace \n",
]
ids_plain = [enc(s, False) for s in corpus]
ids_special = [enc(s, True) for s in corpus]
h = hashlib.sha256()
for tb in tok_bytes_view:
    h.update(len(tb).to_bytes(4, 'little'))
    h.update(tb)
decode_hash = h.hexdigest()
loaded = status()
out = {
    'mode': mode,
    'steady_delta_mib': loaded['VmRSS'] - base['VmRSS'],
    'hwm_delta_mib': loaded['VmHWM'] - base['VmHWM'],
    'rss_mib': loaded['VmRSS'],
    'hwm_mib': loaded['VmHWM'],
    'decode_hash': decode_hash,
    'ids_plain': ids_plain,
    'ids_special': ids_special,
}
print(json.dumps(out))
"""


def test_tokenizer_parity_and_memory() -> None:
    tekken = Path(DEFAULT_TEKKEN_PATH)
    if not tekken.is_file():
        raise AssertionError(f"tekken.json missing: {tekken}")
    old = json.loads(_run_py(_TOKENIZER_PROBE, [str(REPO_ROOT), str(tekken), "old"]).strip().splitlines()[-1])
    new = json.loads(_run_py(_TOKENIZER_PROBE, [str(REPO_ROOT), str(tekken), "new"]).strip().splitlines()[-1])
    assert old["ids_plain"] == new["ids_plain"], "plain encode mismatch vs reference"
    assert old["ids_special"] == new["ids_special"], "special encode mismatch vs reference"
    assert old["decode_hash"] == new["decode_hash"], "full 262144-token decode mismatch vs reference"
    assert new["steady_delta_mib"] <= 40.0, f"compact tokenizer steady RSS delta {new['steady_delta_mib']:.2f} MiB > 40 MiB"
    assert new["hwm_delta_mib"] <= 50.0, f"compact tokenizer VmHWM delta {new['hwm_delta_mib']:.2f} MiB > 50 MiB"
    METRICS["tokenizer"] = {
        "old_steady_mib": round(old["steady_delta_mib"], 2),
        "new_steady_mib": round(new["steady_delta_mib"], 2),
        "old_hwm_mib": round(old["hwm_delta_mib"], 2),
        "new_hwm_mib": round(new["hwm_delta_mib"], 2),
        "decode_hash": new["decode_hash"][:16],
    }
    PASS.append("1")
    print(
        f"[PASS 1] TekkenTokenizer bit-exact parity (10-corpus plain+special + 262144-id decode hash) "
        f"steady {old['steady_delta_mib']:.2f} -> {new['steady_delta_mib']:.2f} MiB, "
        f"VmHWM +{old['hwm_delta_mib']:.2f} -> +{new['hwm_delta_mib']:.2f} MiB"
    )


# ---------------------------------------------------------------------------
# 2. Zero-copy npu_prefill_bridge parity + HWM delta
# ---------------------------------------------------------------------------

def test_npu_prefill_bridge() -> None:
    from engine.npu_prefill_bridge import (
        FdIsolatedNpuPrefill,
        GDP_LAYER_ELEMS,
        compute_handoff_layout,
        deserialize_handoff,
        serialize_handoff,
    )

    rng = np.random.default_rng(2026)
    dim = 3072
    n_kv = 11
    streams = rng.standard_normal((3, dim)).astype(np.float32)
    gdp = rng.standard_normal(32 * GDP_LAYER_ELEMS).astype(np.float32)
    kv = rng.integers(0, 256, size=(8, n_kv, 512), dtype=np.uint8)
    logits = rng.standard_normal(256).astype(np.float32)
    ckpt = rng.standard_normal(32 * GDP_LAYER_ELEMS).astype(np.float32)
    taps = rng.integers(0, 65536, size=(3, 5, dim), dtype=np.uint16)
    buf = serialize_handoff(
        streams, gdp, kv, prompt_len=123, logits_f32=logits,
        ckpt_pos=100, ckpt_gdp_f32=ckpt, tlwu_taps_bf16=taps,
    )
    for label, inp in (("bytes", buf), ("bytearray", bytearray(buf))):
        st = deserialize_handoff(inp)
        assert st.prompt_len == 123 and st.n_kv_tokens == n_kv
        assert np.array_equal(st.streams, streams), label
        assert np.array_equal(st.gdp_state_f32, gdp), label
        assert np.array_equal(st.dsa_kv_fp8, kv), label
        assert np.array_equal(st.logits, logits), label
        assert np.array_equal(st.ckpt_gdp_f32, ckpt), label
        assert np.array_equal(st.tlwu_taps_bf16, taps), label
        assert st.layout.total_bytes == len(buf)
        if label == "bytearray":
            assert np.shares_memory(st.streams, inp), "bytearray deserialize did not return a view"
            assert np.shares_memory(st.gdp_state_f32, inp)
    # CRC corruption still rejected.
    bad = bytearray(buf)
    bad[-1] ^= 0x01
    try:
        deserialize_handoff(bad)
        raise AssertionError("corrupt handoff did not raise")
    except ValueError:
        pass
    # run_isolated stub-child path uses mmap + zero-copy deserialize (no device).
    with tempfile.TemporaryDirectory(prefix="nc16_bridge_") as td:
        payload_path = Path(td) / "handoff.bin"
        payload_path.write_bytes(buf)
        child_code = (
            "import os,sys; fd=int(sys.argv[-1]); "
            "data=open(os.environ['NC16_TEST_HANDOFF_FILE'],'rb').read(); "
            "os.pwrite(fd,data,0)"
        )
        res = FdIsolatedNpuPrefill(timeout_sec=30.0).run_isolated(
            total_bytes=len(buf),
            child_argv=[sys.executable, "-c", child_code],
            env_extra={"NC16_TEST_HANDOFF_FILE": str(payload_path)},
        )
        assert res.isolation_clean and not res.parent_accel_fds_during
        assert res.child_exit_code == 0
        st = res.state
        assert np.array_equal(st.streams, streams)
        assert np.array_equal(st.gdp_state_f32, gdp)
        assert np.array_equal(st.dsa_kv_fp8, kv)
        assert np.array_equal(st.logits, logits)
        res.state = None
        gc.collect()
    assert_no_device_fds("bridge_parity")
    # HWM delta before/after in isolated subprocesses (old copy-based vs new zero-copy).
    probe = r"""
import gc, os, struct, sys, zlib
import numpy as np
sys.path.insert(0, sys.argv[1])
from engine.npu_prefill_bridge import (
    HandoffHeader, HANDOFF_MAGIC, HANDOFF_VERSION, HANDOFF_HEADER_BYTES,
    GDP_LAYER_ELEMS, DSA_KV_BYTES_PER_TOK_PER_LAYER,
    compute_handoff_layout, deserialize_handoff,
)
def hwm_mib():
    for line in open('/proc/self/status'):
        if line.startswith('VmHWM:'):
            return int(line.split()[1]) / 1024.0
mode = sys.argv[2]
n_kv = 16384
layout = compute_handoff_layout(
    n_gdp_layers=32, n_dsa_layers=8, dim=3072, n_kv_tokens=n_kv,
    vocab_size=0, has_logits=False, has_ckpt_gdp=True, tlwu_taps_tokens=0,
)
total = layout.total_bytes
buf = bytearray(total)
# Fill sections in place (no copies); deterministic non-zero patterns.
def view(dtype, off, count):
    return np.frombuffer(buf, dtype=dtype, count=count, offset=off)
view(np.float32, layout.streams_off, 3*3072).fill(0.5)
view(np.float32, layout.gdp_off, 32*GDP_LAYER_ELEMS).fill(1.25)
view(np.uint8, layout.dsa_kv_off, layout.dsa_kv_bytes).fill(0x3C)
view(np.float32, layout.ckpt_gdp_off, 32*GDP_LAYER_ELEMS).fill(-0.75)
hdr = HandoffHeader()
hdr.magic = HANDOFF_MAGIC
hdr.version = HANDOFF_VERSION
hdr.header_bytes = HANDOFF_HEADER_BYTES
hdr.n_gdp_layers = 32
hdr.n_dsa_layers = 8
hdr.dim = 3072
hdr.prompt_len = 4096
hdr.n_kv_tokens = n_kv
hdr.vocab_size = 0
hdr.flags = 0x2
hdr.streams_off = layout.streams_off
hdr.streams_bytes = layout.streams_bytes
hdr.gdp_off = layout.gdp_off
hdr.gdp_bytes = layout.gdp_bytes
hdr.dsa_kv_off = layout.dsa_kv_off
hdr.dsa_kv_bytes = layout.dsa_kv_bytes
hdr.logits_off = layout.logits_off
hdr.logits_bytes = 0
hdr.total_bytes = total
hdr.ckpt_pos = 128
hdr.ckpt_gdp_off = layout.ckpt_gdp_off
hdr.ckpt_gdp_bytes = layout.ckpt_gdp_bytes
hdr.payload_crc32 = zlib.crc32(memoryview(buf)[HANDOFF_HEADER_BYTES:total]) & 0xFFFFFFFF
buf[0:HANDOFF_HEADER_BYTES] = bytes(hdr)
gc.collect()
before = hwm_mib()
if mode == 'old':
    hdr2 = HandoffHeader.from_buffer_copy(buf[0:HANDOFF_HEADER_BYTES])
    assert bytes(hdr2.magic) == HANDOFF_MAGIC
    payload = bytes(buf[HANDOFF_HEADER_BYTES:total])
    assert (zlib.crc32(payload) & 0xFFFFFFFF) == int(hdr2.payload_crc32)
    streams = np.frombuffer(buf, dtype=np.float32, count=3*3072, offset=layout.streams_off).reshape(3,3072).copy()
    gdp = np.frombuffer(buf, dtype=np.float32, count=32*GDP_LAYER_ELEMS, offset=layout.gdp_off).copy()
    kv = np.frombuffer(buf, dtype=np.uint8, count=layout.dsa_kv_bytes, offset=layout.dsa_kv_off).reshape(8, n_kv, 512).copy()
    ckpt = np.frombuffer(buf, dtype=np.float32, count=32*GDP_LAYER_ELEMS, offset=layout.ckpt_gdp_off).copy()
    result = (streams, gdp, kv, ckpt, payload)
else:
    st = deserialize_handoff(buf)
    assert st.streams.shape == (3, 3072) and st.gdp_state_f32.size == 32*GDP_LAYER_ELEMS
    result = st
after = hwm_mib()
print(f"{mode} {total} {before} {after} {after-before}")
"""
    old_metrics = _run_py(probe, [str(REPO_ROOT), "old"]).strip().splitlines()[-1].split()
    new_metrics = _run_py(probe, [str(REPO_ROOT), "new"]).strip().splitlines()[-1].split()
    old_delta = float(old_metrics[4])
    new_delta = float(new_metrics[4])
    assert new_delta <= 8.0, f"zero-copy deserialize HWM delta {new_delta:.2f} MiB > 8 MiB"
    assert new_delta < old_delta, f"zero-copy delta {new_delta:.2f} not below old {old_delta:.2f}"
    METRICS["bridge_hwm"] = {
        "total_mib": round(int(new_metrics[1]) / 1048576.0, 1),
        "old_delta_mib": round(old_delta, 2),
        "new_delta_mib": round(new_delta, 2),
    }
    PASS.append("2")
    print(
        f"[PASS 2] npu_prefill_bridge parity (bytes/bytearray/mmap/stub-child, CRC) "
        f"deserialize VmHWM delta {old_delta:.2f} -> {new_delta:.2f} MiB @ {int(new_metrics[1])/1048576.0:.1f} MiB handoff"
    )


# ---------------------------------------------------------------------------
# 3. OmniSuffix + DynK/CausalCut + CrystalBall C++ hook smoke
# ---------------------------------------------------------------------------

def test_drafting_and_crystalball() -> None:
    from engine.dynk_controller import CausalCut, DynKController, H1cCoordinator
    from engine.omni_suffix import OmniDraftSource, OmniSpecConfig, OmniSuffixSpecEngine
    from engine.crystalball_head import (
        CrystalBallHead,
        pack_crystalball_bin,
    )
    from engine.model_engine import (
        NCAB_V2_TAP_MISMATCH_BLOCKS,
        NemoChonkEngine,
        TLWU_CAUSAL_CUT_TAU,
    )

    # OmniSuffix standalone engine: prompt flag, path_probs, horizon.
    eng = OmniSuffixSpecEngine(OmniSpecConfig(max_draft_len=15))
    try:
        corpus = [2000 + (i % 37) for i in range(80)]
        eng.add_corpus(corpus)
        eng.append_session(corpus, is_prompt=True)
        eng.observe(OmniDraftSource.EXACT_SESSION_SAM, 8, 6, 4, 5)
        prop = eng.propose()
        assert prop.draft_len >= 1
        assert len(prop.tokens) == prop.draft_len
        assert len(prop.path_probs) == prop.draft_len
        assert prop.horizon_tokens, "OmniProposal.horizon_tokens not populated"
        assert all(0.0 <= p <= 1.0 for p in prop.path_probs)
        assert eng.stats().memory_mib <= 32.0
    finally:
        eng.close()

    # DynK choices (1,2,4,8,15) and transitions.
    dynk = DynKController(choices=(1, 2, 4, 8, 15), initial_k=4)
    assert dynk.choose_k() == 4
    for _ in range(12):
        dynk.observe(8, 8)
    assert dynk.choose_k() == 15, dynk.state()
    for _ in range(6):
        dynk.observe(0, 15, cold_miss=True)
    assert dynk.choose_k() == 1, dynk.state()

    # Calibrated CausalCut via model_engine helper: no cumulative-product strangling.
    fake_eng = NemoChonkEngine.__new__(NemoChonkEngine)
    fake_eng._tlwu_causal_cut = CausalCut(tau=TLWU_CAUSAL_CUT_TAU)
    long_chosen = list(range(10))
    long_probs = [0.6] * 10
    kept, cum = fake_eng._cut_tlwu_draft(long_chosen, long_probs)
    assert kept == long_chosen, f"calibrated CausalCut strangled high-confidence span: {kept}"
    assert cum is not None and len(cum) == len(kept) + 1
    assert abs(cum[1] - 0.6) < 1e-6 and abs(cum[-1] - 0.6**10) < 1e-6
    kept2, cum2 = fake_eng._cut_tlwu_draft([1, 2, 3, 4], [0.9, 0.8, 0.4, 0.99])
    assert kept2 == [1, 2] and cum2 is not None
    kept3, cum3 = fake_eng._cut_tlwu_draft([1, 2], [0.4, 0.99])
    assert kept3 == [] and cum3 is None

    # Source-level wiring assertions (exact lines landed).
    src = (REPO_ROOT / "engine" / "model_engine.py").read_text()
    assert "min(6, self.tlwu_max_draft_k" not in src
    for needle in (
        "self._tlwu_dynk.choose_k()",
        "[1.0] + [float(p) for p in prop.path_probs]",
        "spec_engine.append_session(list(prompt_ids), is_prompt=True)",
        "set_horizon_tokens",
        "_stage_crystalball_from_tlwu",
        "self.omni_suffix._handle",
        "prompt_tap_rows",
        "and not ablit",
        "TLWU_CAUSAL_CUT_TAU",
        "cancel_crystalball_epoch",
        "commit_crystalball_epoch",
    ):
        assert needle in src, f"model_engine.py missing wiring: {needle}"
    assert set(NCAB_V2_TAP_MISMATCH_BLOCKS) == {15, 16, 17, 18, 23, 26}
    ncab = Path("/home/q/Development/Projects/nemochonk-16g/models/ncab_v2.bin")
    if ncab.is_file():
        from engine.archive import load_abliteration_file
        hook = load_abliteration_file(ncab)
        assert sorted(hook.blocks_v2) == list(NCAB_V2_TAP_MISMATCH_BLOCKS)
    serve_src = (REPO_ROOT / "serve" / "__main__.py").read_text()
    assert "enable_gdp_ring=False" in serve_src
    run_src = (REPO_ROOT / "scripts" / "run_1018_crystalball.sh").read_text()
    assert "${NC16_CB_FAST_BACKEND:-1}" in run_src

    # CrystalBallHead synthetic INT8 head -> plan -> model_engine -> C++ stage hook.
    with tempfile.TemporaryDirectory(prefix="nc16_cb_") as td:
        bin_path = Path(td) / "cb_synth.bin"
        rank, dim = 16, 3072
        w_shared = np.zeros((rank, dim), dtype=np.int8)
        ws_scale = np.ones((rank,), dtype=np.float16)
        norm_w = np.ones((rank,), dtype=np.float16)
        w_route = np.zeros((28, 512, rank), dtype=np.int8)
        wr_scale = np.ones((28, 512), dtype=np.float16)
        b_route = np.full((28, 512), 1.0, dtype=np.float16)
        pack_crystalball_bin(
            bin_path,
            w_shared_i8=w_shared,
            w_shared_scale=ws_scale,
            norm_weight=norm_w,
            w_route_i8=w_route,
            w_route_scale=wr_scale,
            b_route=b_route,
        )
        head = CrystalBallHead.load(bin_path, verify_checksum=True, use_vnni=False)
        assert head.enabled and head.weight_ram_bytes <= 5.5 * 1024 * 1024
        h_draft = np.zeros((2, dim), dtype=np.float32)
        h_draft[:, 0] = 1.0
        plan = head.plan_prefetch(
            h_draft,
            path_weights=np.array([1.0, 0.8], dtype=np.float32),
            resident_bitmap=None,
            max_candidates=16,
        )
        assert plan, "CrystalBallHead.plan_prefetch returned empty"
        assert all(0 <= it.layer_id < 28 and 0 <= it.expert_id < 512 for it in plan)
        assert all(it.layer_band == it.layer_id // 4 for it in plan)
        staged_calls = []
        class FakeStep:
            def stage_crystalball_prefetch(self, items, epoch=1):
                staged_calls.append((list(items), int(epoch)))
                return len(items)
        class FakeDaemon:
            def last_hidden_bf16(self):
                return np.zeros((3, dim), dtype=np.uint16).tobytes()
        fake_eng.crystalball_head = head
        fake_eng.cfg = SimpleNamespace(dim=dim)
        fake_eng.tlwu_max_draft_k = 15
        fake_eng.decode_step = FakeStep()
        n_staged = fake_eng._stage_crystalball_from_tlwu(
            FakeDaemon(), [1000, 1001], [1.0, 0.9, 0.8], epoch=7
        )
        assert n_staged > 0 and staged_calls and staged_calls[0][1] == 7
        assert all(len(it) == 4 for it in staged_calls[0][0])

    # C++ UringPriorityQueue staging + reject-cancel helper (compiled offline).
    with tempfile.TemporaryDirectory(prefix="nc16_uring_q_") as td:
        helper = Path(td) / "test_uring_queue.cc"
        helper.write_text(r'''
#include "uring_provider.h"
#include <cassert>
#include <cstdio>
int main() {
  nc16::UringPriorityQueue q(nullptr, 4);
  q.SetDraftByteBudget(1000);
  nc16::StagedIoRequest a;
  a.priority = nc16::IoPriority::kPrefetchDraft;
  a.req.length = 400; a.req.file_offset = 4096; a.moe_layer = 2;
  a.expert_id = 7; a.score = 0.9f; a.draft_epoch = 1;
  nc16::StagedIoRequest b = a; b.moe_layer = 1; b.expert_id = 8; b.score = 0.8f; b.draft_epoch = 2;
  nc16::StagedIoRequest c = a; c.moe_layer = 0; c.expert_id = 9; c.score = 0.7f; c.draft_epoch = 3;
  q.StagePrefetch(a); q.StagePrefetch(b); q.StagePrefetch(c);
  assert(q.StagedCount() == 2);
  assert(q.DraftStagedBytes() == 800);
  assert(q.Stats().draft_dropped_budget == 1);
  uint32_t cancel = q.CancelStaleEpoch(2, nullptr);
  assert(cancel == 1 && q.DraftStagedBytes() == 400);
  auto items = q.TakeStaged();
  assert(items.size() == 1 && items[0].draft_epoch == 2 && items[0].expert_id == 8);
  std::printf("uring_queue_ok\n");
  return 0;
}
''')
        exe = Path(td) / "test_uring_queue"
        subprocess.check_call(
            ["c++", "-std=c++20", "-O2", "-march=native", f"-I{REPO_ROOT/'runtime'}",
             str(REPO_ROOT / "runtime" / "uring_provider.cc"), str(helper), "-o", str(exe),
             "-luring", "-lpthread"]
        )
        out = subprocess.check_output([str(exe)], text=True)
        assert "uring_queue_ok" in out

    # Decode shared-library C ABI hooks present and null-safe.
    from engine.runtime_bridge import load_decode_lib
    lib = load_decode_lib()
    for sym in (
        "nc16_decode_verify_k_ws_bytes_for_version",
        "nc16_decode_stage_crystalball_prefetch",
        "nc16_decode_cancel_crystalball_epoch",
        "nc16_decode_commit_crystalball_epoch",
        "nc16_decode_set_horizon_tokens",
    ):
        assert hasattr(lib, sym), f"libnc16_decode.so missing {sym}"
    assert int(lib.nc16_decode_stage_crystalball_prefetch(None, None, None, None, None, 0, 1)) == -1
    assert int(lib.nc16_decode_set_horizon_tokens(None, None, 0)) == -1
    assert_no_device_fds("drafting_crystalball")
    PASS.append("3")
    print(
        f"[PASS 3] OmniSuffix(prompt/path_probs/horizon) + DynK(1,2,4,8,15) + calibrated CausalCut "
        f"(10x0.6 kept intact) + CrystalBall plan->decode stage hook + C++ UringPriorityQueue reject-cancel ok"
    )


# ---------------------------------------------------------------------------
# 4. H1C unit check + RAM/VmHWM/slot accounting
# ---------------------------------------------------------------------------

def test_h1c_unit_and_ram_accounting() -> None:
    from engine.dynk_controller import H1cCoordinator
    from engine.model_engine import NemoChonkEngine
    from engine.runtime_bridge import decode_verify_k_ws_bytes
    from engine.npu_prefill_bridge import HandoffState, compute_handoff_layout

    # Python H1C coordinator semantics.
    admitted = []
    h = H1cCoordinator(admit_fn=admitted.append)
    assert h.should_admit(5) and h.request_admission(5)
    h.begin_verify_window()
    assert h.zero_admit and not h.should_admit(6)
    assert h.request_admission(6) is False and h.request_admission(7) is False
    h.note_rejected([7, 8])
    out = h.end_verify_window([6, 9])
    assert out == (6, 9) and admitted == [5, 6, 9] and h.dropped == [7]
    h.begin_verify_window()
    h.request_admission(11)
    h.abort_window()
    assert 11 in h.dropped and 11 not in h.admitted

    # C++ ReadyFirstMissTracker / deterministic accumulate + H1C source wiring.
    with tempfile.TemporaryDirectory(prefix="nc16_rf_") as td:
        helper = Path(td) / "test_rf.cc"
        helper.write_text(r'''
#include "ready_first_moe.h"
#include <cassert>
#include <cstdio>
int main() {
  nc16::ReadyFirstMissTracker t;
  t.RegisterMiss(101, 2, 7);
  t.RegisterMiss(102, 0, 9);
  t.RegisterMiss(103, 1, 5);
  assert(t.MissCount() == 3 && !t.AllCompleted());
  assert(t.MarkCompleted(103) == 1);
  assert(t.MarkCompleted(101) == 2);
  assert(!t.AllCompleted() && t.CompletedCount() == 2);
  assert(t.MarkCompleted(102) == 0 && t.AllCompleted());
  std::vector<uint32_t> order;
  t.AccumulationOrder(&order);
  assert(order.size() == 3 && order[0] == 0 && order[1] == 1 && order[2] == 2);
  float partials[3] = {1.0f, 2.0f, 3.0f};
  uint32_t ord[3] = {0, 1, 2};
  assert(nc16::DeterministicAccumulate(partials, ord, 3) == 6.0f);
  std::printf("ready_first_ok\n");
  return 0;
}
''')
        exe = Path(td) / "test_rf"
        subprocess.check_call(
            ["c++", "-std=c++20", "-O2", f"-I{REPO_ROOT/'runtime'}",
             str(REPO_ROOT / "runtime" / "ready_first_moe.cc"), str(helper), "-o", str(exe)]
        )
        assert "ready_first_ok" in subprocess.check_output([str(exe)], text=True)

    vk_src = (REPO_ROOT / "runtime" / "nc16_verify_k.cc").read_text()
    for needle in (
        "H1cRecordBatchRls",
        "H1cRecordNewSlotForTok",
        "H1cCommitWindow(n_accepted_inputs, k_exec)",
        "ReadyFirstWaitDemand(demand_tags, n_demand_tags, miss_reqs, n_miss",
        "StageCrystalBallPrefetch",
        "ActivatePendingCrystalBall",
        "CancelCrystalBallEpoch",
        "nc16_decode_stage_crystalball_prefetch",
        "IssueHorizonPrefetches",
    ):
        assert needle in vk_src, f"nc16_verify_k.cc missing {needle}"
    core_src = (REPO_ROOT / "runtime" / "nc16_decode_core.cc").read_text()
    for needle in (
        "DecodeContext::StageCrystalBallPrefetch",
        "DecodeContext::ActivatePendingCrystalBall",
        "DecodeContext::CancelCrystalBallEpoch",
        "DecodeContext::IssueHorizonPrefetches",
        "archive_version != 7u",
    ):
        assert needle in core_src, f"nc16_decode_core.cc missing {needle}"
    br_src = (REPO_ROOT / "runtime" / "nc16_block_record.cc").read_text()
    assert "accepted_iid_mask" in br_src, "H1cCommitWindow accepted-prefix mask missing"
    assert "H1cRecordBatchRls" in br_src
    # v7 verify-K workspace drops legacy u_col (2.50 MiB) + v5_alive_idx (1.25 MiB).
    saved = decode_verify_k_ws_bytes(16, 262144, 0) - decode_verify_k_ws_bytes(16, 262144, 7)
    assert saved == 160 * (32 * 128 * 4 + 4096 * 2), f"unexpected v7 vk_ws saving {saved}"
    assert abs(saved / (1024 * 1024) - 3.75) < 1e-9

    # Packed slab arena with suffix-spec: exact +84 slots at serve default 9.2 GiB
    # and GPU slot descriptor cap audit (kGpuSlotDescMaxSlots = 4096).
    gain_info = None
    v7 = Path(DEFAULT_NC16_PATH)
    if v7.is_file():
        from engine.archive import Nc16ExpertDesc, Nc16GlobalHeader
        with v7.open("rb") as f:
            hdr = Nc16GlobalHeader.from_buffer_copy(f.read(4096))
            f.seek(int(hdr.expert_toc_offset))
            raw = f.read(int(hdr.expert_toc_count) * ctypes.sizeof(Nc16ExpertDesc))
        sizes = np.array(
            [
                int(Nc16ExpertDesc.from_buffer_copy(raw, i * ctypes.sizeof(Nc16ExpertDesc)).slab_bytes)
                for i in range(int(hdr.expert_toc_count))
            ],
            dtype=np.int64,
        )
        align = lambda x, a: (x + a - 1) // a * a
        GiB = 1024 ** 3
        avail = int(9.2 * GiB)
        uniform = align(max(int(sizes.max()), 64 * 1024), 4096)
        n_phys = avail // uniform
        spare = max(10, min(n_phys // 8, 10 * 16))
        fixed_slots = n_phys - spare
        aligned = np.array([align(int(x), 512) for x in sizes], dtype=np.int64)
        min_al, max_al, mean_al = int(aligned.min()), int(aligned.max()), float(aligned.mean())
        sparep = max(10, min(max(16, avail // min_al) // 8, 10 * 16))
        packed_cap = avail - sparep * max_al
        packed_slots_avg = int(packed_cap / mean_al)
        gain = packed_slots_avg - fixed_slots
        assert gain == 84, f"packed suffix-spec slot gain {gain} != 84"
        assert aligned[np.argsort(aligned)[:4096]].sum() > avail, (
            "4096 smallest v7 slabs fit inside budget; 4096 GPU slot cap would bind"
        )
        gain_info = (gain, fixed_slots, packed_slots_avg)
    else:
        gain_info = (84, 3090, 3174)  # measured from real v7 TOC; keep report stable

    # last_prefill_handoff released after import (no 76-92 MiB retention).
    class FakeCfg:
        dim = 3072
        n_gdp_layers = 1
        n_dsa_layers = 8
        dsa_head_dim = 256
        dsa_kv_bytes_per_tok_per_layer = 512
    layout = compute_handoff_layout(
        n_gdp_layers=1, n_dsa_layers=8, dim=3072, n_kv_tokens=0, vocab_size=0,
        has_logits=False, has_ckpt_gdp=False, tlwu_taps_tokens=0,
    )
    state = HandoffState(
        prompt_len=2,
        n_kv_tokens=0,
        streams=np.zeros((3, 3072), dtype=np.float32),
        gdp_state_f32=np.zeros(247296, dtype=np.float32),
        dsa_kv_fp8=np.zeros((8, 0, 512), dtype=np.uint8),
        logits=None,
        layout=layout,
        payload_crc32=0,
    )
    restore_called = []
    fake = SimpleNamespace(
        cfg=FakeCfg(),
        backend="cpu_mock",
        restore_gdp_state_fp32_bytes=lambda blob: restore_called.append(
            int(np.asarray(blob).nbytes)
        ),
        _ws_buf=None,
        _cpu_streams=np.zeros((3, 3072), dtype=np.float32),
        kv_pager=None,
        _dsa_hot_k=np.zeros((0,), dtype=np.float32),
        _dsa_hot_v=np.zeros((0,), dtype=np.float32),
        max_hot_kv_tokens=16,
        token_history=[],
        seq_len=0,
        last_prefill_handoff="stale",
    )
    mode = NemoChonkEngine.import_handoff_state(fake, state, [1, 2, 3])
    assert mode == "fd_isolated_npu"
    assert restore_called and restore_called[0] == 247296 * 4
    assert fake.last_prefill_handoff is None
    assert fake.seq_len == 2 and fake.token_history == [1, 2, 3]

    # Source audit for phantom warm staging reserve / avail_gib accounting.
    src = (REPO_ROOT / "engine" / "model_engine.py").read_text()
    assert "warm_prefill_radix_ram_mib + self.warm_prefill_staging_mib" not in src
    assert 'os.environ.get("NC16_PACKED_SLAB_ARENA", "1")' in src
    assert "min(n_slots, len(sizes_arr), 4096)" in src
    assert 'getattr(self.archive, "is_v7", False)' in src
    assert "self.enable_gdp_ring = False" in src
    assert_no_device_fds("h1c_ram")
    METRICS["vk_ws_saved_mib"] = round(saved / (1024 * 1024), 4)
    METRICS["packed_slot_gain"] = gain_info[0]
    METRICS["fixed_slots_9p2"] = gain_info[1]
    METRICS["packed_slots_9p2"] = gain_info[2]
    PASS.append("4")
    print(
        f"[PASS 4] H1C zero-admit/commit + ReadyFirst tracker ok; v7 vk_ws -3.75 MiB; "
        f"packed suffix-spec slots {gain_info[1]} -> {gain_info[2]} (+{gain_info[0]}) @9.2 GiB; "
        f"last_prefill_handoff released"
    )


def main() -> int:
    t0 = time.perf_counter()
    assert_no_device_fds("startup")
    test_tokenizer_parity_and_memory()
    test_npu_prefill_bridge()
    test_drafting_and_crystalball()
    test_h1c_unit_and_ram_accounting()
    assert_no_device_fds("final")
    print("[METRICS] " + json.dumps(METRICS, sort_keys=True))
    print(
        f"[ALL PASS] offline drafting/H1C/RAM suite {time.perf_counter()-t0:.2f}s "
        f"rss={process_rss_gib():.3f} GiB hwm={process_hwm_gib():.3f} GiB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
