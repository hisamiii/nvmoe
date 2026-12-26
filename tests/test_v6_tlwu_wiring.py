#!/usr/bin/env python3
"""CPU-only wiring tests for the v6.nc16 tlwu Q3_G64 speculative wire.

Run (torch python needs the rocm llvm lib path for libgomp):
  LD_LIBRARY_PATH=/home/q/Development/Projects/yet-another-halo-engine/external/rocm10/x_llvm/opt/rocm/core-10.0/lib/llvm/lib \
  HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 \
    nice -n 19 /home/q/Downloads/bin/python3 tests/test_v6_tlwu_wiring.py

Optional (loads the real 164.85 MiB q3_g64 drafter + selector, peak RSS
gated by the caller): NC16_TEST_REAL_TLWU=1 ... same command.

Sections:
  A. static source audits (no torch): NC16_TAP_CAPTURE guards/sites,
     tap_valid_mask lifecycle, tap kernel purity, v6 verify-k absence.
  B. verify dispatch resolution + bench script v6 audit mode.
  C. tlwu drafter auto-location + tiny save/load roundtrip (torch).
  D. TlwuSpeculativeDriver ingest/draft/truncate (torch, tiny drafter).
  E. generate_speculative state machine with mock decode step + driver:
     all-accept, mismatch correction, bit-exact equivalence vs pure K=1,
     rollback-free stepped sequence, error paths. (no torch)
  F. v5 zero-regression + v6 fallback wiring via fake .nc16 headers
     (cpu_mock engine, no GPU).
  G. slot-4 tap parity validator determinism (torch).
"""

import os

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "2")

import ctypes
import importlib.util
import struct
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

try:
    import torch

    TORCH_OK = True
except Exception as e:  # pragma: no cover - torch-less pythons
    torch = None
    TORCH_OK = False
    TORCH_ERR = str(e)

from engine.tlwu_spec import (  # noqa: E402
    TAP_SLOTS,
    V6_VERIFY_K_AUDIT,
    TlwuSpeculativeDriver,
    auto_locate_tlwu_q3,
    load_tlwu_q3_drafter,
    resolve_verify_dispatch,
    tlwu_search_paths,
    validate_slot4_parity,
)
import engine.tlwu_spec as tlwu_spec  # noqa: E402

PASS = []
FAIL = []
SKIP = []


def check(name, fn):
    try:
        fn()
    except Exception as e:
        FAIL.append((name, f"{type(e).__name__}: {e}"))
        print(f"FAIL {name}: {type(e).__name__}: {e}", flush=True)
    else:
        PASS.append(name)
        print(f"PASS {name}", flush=True)


def skip(name, why):
    SKIP.append((name, why))
    print(f"SKIP {name}: {why}", flush=True)


def expect_raises(exc_type, fn, contain=None):
    try:
        fn()
    except exc_type as e:
        if contain is not None:
            assert contain in str(e), f"{contain!r} not in {str(e)!r}"
        return e
    except Exception as e:
        raise AssertionError(f"expected {exc_type.__name__}, got {type(e).__name__}: {e}")
    raise AssertionError(f"expected {exc_type.__name__}, nothing raised")


# ---------------------------------------------------------------------------
# A. static source audits
# ---------------------------------------------------------------------------

_RUNTIME = REPO_ROOT / "runtime"
# modular decode-step split (replaces the monolithic runtime/nc16_decode_step.cc):
# member decls live in nc16_decode_internal.h, definitions in the per-TU .cc files.
# CC = header + all TUs (declaration checks); CC_IMPL = TUs only (definition and
# call-site counts, where header decls would add extra textual occurrences).
DECODE_SPLIT_TUS = [
    "nc16_decode_core.cc",
    "nc16_k1_fast.cc",
    "nc16_v6_moe.cc",
    "nc16_v6_dense.cc",
    "nc16_gdp_dsa.cc",
    "nc16_block_record.cc",
    "nc16_verify_k.cc",
    "nc16_penumbra.cc",
    "nc16_probe.cc",
]
CC = (_RUNTIME / "nc16_decode_internal.h").read_text() + "\n" + "\n".join(
    (_RUNTIME / n).read_text() for n in DECODE_SPLIT_TUS
)
CC_IMPL = "\n".join((_RUNTIME / n).read_text() for n in DECODE_SPLIT_TUS)
V6_DENSE_CC = (_RUNTIME / "nc16_v6_dense.cc").read_text()
BLOCK_RECORD_CC = (_RUNTIME / "nc16_block_record.cc").read_text()
VERIFY_K_CC = (_RUNTIME / "nc16_verify_k.cc").read_text()
LOOM_DIR = REPO_ROOT / "kernels" / "gpu"


def _window(start_marker, end_marker, text=CC):
    i = text.index(start_marker)
    j = text.index(end_marker, i)
    return text[i:j]


def test_tap_guard_order_zero_overhead():
    """MaybeCaptureTap early-returns before any Dispatch when disabled."""
    body = _window("int DecodeContext::MaybeCaptureTap(int32_t tap_slot",
                   "int32_t DecodeContext::TapSlotForSubIdx", text=V6_DENSE_CC)
    guard1 = "if (!tap_capture_enabled || tap_slot < 0 || tap_slot > 4) return 0;"
    guard2 = "if (!kernels.tap_copy || gpu_tap_xnorm_off == 0) return 0;"
    dispatch = "return Dispatch(kernels.tap_copy"
    assert guard1 in body and guard2 in body and dispatch in body
    assert body.index(guard1) < body.index(dispatch)
    assert body.index(guard2) < body.index(dispatch)
    # valid-mask bit set after the guards, before the dispatch
    bit = "tap_valid_mask |= (1u << static_cast<uint32_t>(tap_slot));"
    assert bit in body
    assert body.index(guard2) < body.index(bit) < body.index(dispatch)


def test_tap_slot_mapping():
    body = _window("int32_t DecodeContext::TapSlotForSubIdx",
                   "int DecodeContext::DispatchWriteStreams", text=V6_DENSE_CC)
    for sub, slot in ((5, 0), (21, 1), (39, 2), (57, 3)):
        assert f"case {sub}: return {slot};" in body, f"missing case {sub}"
    assert "default: return -1;" in body


def test_slot4_capture_site():
    """Slot 4 = final readout (target layer 72), skipped for NO_LOGITS."""
    assert BLOCK_RECORD_CC.count("MaybeCaptureTap(4, 1)") == 1
    i = BLOCK_RECORD_CC.index("MaybeCaptureTap(4, 1)")
    fn_start = BLOCK_RECORD_CC.rindex("int DecodeContext::RecordFinalReadoutAndLmHead", 0, i)
    head = BLOCK_RECORD_CC[fn_start:i]
    assert "if (mode == NC16_DECODE_NO_LOGITS) return 0;" in head
    assert "slot 4 = final readout (target layer 72)" in head


def test_tap_call_sites_count():
    """6 capture call sites + 1 definition = 7 textual occurrences."""
    assert CC_IMPL.count("MaybeCaptureTap(") == 7, CC_IMPL.count("MaybeCaptureTap(")
    # the chained 1-CB recording loop site lives inside nc16_decode_step_token
    i = VERIFY_K_CC.index("c->MaybeCaptureTap(DecodeContext::TapSlotForSubIdx(b.sub_idx), 1)")
    fn_start = VERIFY_K_CC.rindex("int nc16_decode_step_token(", 0, i)
    assert fn_start < i
    # sub_idx-mapped sites: 4 unqualified + 1 qualified
    assert CC.count("MaybeCaptureTap(TapSlotForSubIdx(b.sub_idx), 1)") == 4


def test_aux_layout_and_alloc_gated():
    """Zero overhead when disabled: no tap area allocated, no aux tail."""
    assert "if (tap_capture) {" in CC  # ComputeK1AuxLayout tap area gate
    guard = "if (c->tap_capture_enabled) {\n      c->gpu_tap_xnorm_off = alloc_tail(5ULL * 3072ULL * sizeof(float));"
    assert guard in CC, "tap xnorm alloc not gated on tap_capture_enabled"


def test_read_taps_guard_and_valid_mask():
    assert '"nc16_decode_read_taps: tap capture not enabled"' in CC
    assert "out_meta[2] = static_cast<int32_t>(c->tap_valid_mask);" in CC


def test_valid_mask_lifecycle():
    """meta[2] valid mask: field, per-token reset, 1-CB save/restore."""
    assert "uint32_t tap_valid_mask = 0;" in CC
    assert "uint32_t cached_1cb_tap_mask = 0;" in CC
    assert "c->tap_valid_mask = 0;" in CC  # per-token reset in step_token
    assert "c->tap_valid_mask = c->cached_1cb_tap_mask;" in CC  # replay restore
    assert "c->cached_1cb_tap_mask = c->tap_valid_mask;" in CC  # record save
    # reset happens inside the tap_capture_enabled-guarded meta block
    i = CC.index("c->tap_valid_mask = 0;")
    head = CC[max(0, i - 200) : i]
    assert "tap_capture_enabled" in head


def test_tap_kernel_pure_f32_copy():
    loom = (LOOM_DIR / "nc16_decode_ops.loom").read_text()
    i = loom.index('export("nc16_tap_copy")')
    j = loom.find("\nkernel.def", i + 10)
    body = loom[i : j if j >= 0 else len(loom)]
    assert body.count("view.load") == 1, "tap_copy must load exactly once"
    assert "view.store %val, %dv[%ik] : f32" in body, "stored value must be the loaded value"
    assert "view<[%n]xf32>" in body
    # no arithmetic between load and store (pure copy)
    load_i = body.index("view.load")
    store_i = body.index("view.store")
    between = body[load_i:store_i]
    for op in ("add", "mul", "sub", "fadd", "fmul"):
        assert op not in between, f"unexpected arithmetic {op} in tap_copy"


def _all_loom_exports():
    exports = set()
    for p in sorted(LOOM_DIR.glob("*.loom")):
        txt = p.read_text()
        pos = 0
        while True:
            i = txt.find('export("', pos)
            if i < 0:
                break
            j = txt.index('")', i)
            exports.add(txt[i + 8 : j])
            pos = j
    return exports


def test_v6_verify_kernels_missing():
    """Legacy v2/v3/v5 verify kernels gain no v6 codec dispatch, while the
    native #1048 nc16_v6_* family (ed4978d, 6 ASAN-clean kernels in
    kernels/gpu/nc16_verify_k_v6.loom) is the proven v6 verify path and must
    exist. C++ still hard-rejects the legacy gaps. (updated for the unified
    tree: this test predates nc16_verify_k_v6.loom, which did not exist on
    the tlwu-wire branch.)"""
    exports = _all_loom_exports()
    assert len(exports) > 50
    # K=1 v6 kernels exist (sequential fallback baseline)
    for sym in (
        "sfc_bf16_shk2_gemv",
        "nc16_dwz48_w2_zskip",
        "nc16_k1_huf_pair_w1_batch",
        "nc16_k1_huf_pair_w2_zskip_batch",
        "nc16_k1_e8m0_v5_batch",
        "nc16_penumbra_argmax",
    ):
        assert sym in exports, f"K=1 kernel {sym} missing from loom exports"
    # native v6 verify family (#1048): proven live by
    # tests/live_v6_verifyk_parity.py (K=1,2,4,8,16 exact parity).
    for sym in (
        "nc16_v6_shk2_verify_k4",
        "nc16_v6_shk2_verify_k8",
        "nc16_v6_shk2_verify_k16",
        "nc16_v6_dwz48_w2_zskip_verify_k",
        "nc16_v6_huf_pair_w1_verify_k_batch",
        "nc16_v6_huf_pair_w2_zskip_verify_k_batch",
    ):
        assert sym in exports, f"native v6 verify kernel {sym} missing from loom exports"
    # legacy families (v2/v3/v5 names) must not grow v6 codec verify exports;
    # the nc16_v6_* namespace above is the only allowed v6 codec-verify family.
    # the nc16_v7_* wide-bitstream family (#1066 f417c94, 7 b128 exports in
    # kernels/gpu/nc16_v7_wide_bitstream.loom) is the allowed v7 verify family.
    for e in exports:
        low = e.lower()
        if "verify" in low and not low.startswith(("nc16_v6_", "nc16_v7_")):
            for codec in ("shk2", "dwz48", "dwz_48", "huf_pair", "hufpair", "e8m0"):
                assert codec not in low, f"unexpected legacy v6 verify export {e}"
    # C++ hard rejects / error strings proving the legacy gaps
    assert '"missing nc16_mxfp4_w1_verify_k / w2_raw_verify_k kernels"' in CC
    # VkDispatchUniqueExpertsW1W2 dispatches both slab families natively:
    # IsV5Slab (v5) and IsV6Slab (native v6 verify, added by the #1046/#1048
    # line; the pre-unification tree had no IsV6Slab branch here).
    i = VERIFY_K_CC.index("int DecodeContext::VkDispatchUniqueExpertsW1W2")
    j = VERIFY_K_CC.index("\nint DecodeContext::", i + 10)
    body = VERIFY_K_CC[i:j]
    assert "IsV5Slab" in body
    assert "IsV6Slab" in body
    # audit table covers LEGACY dispatch names only (engine/tlwu_spec.py);
    # the native nc16_v6_* family above rides the IsV6Slab branch instead.
    assert len(V6_VERIFY_K_AUDIT) == 5
    assert all(e["status"] == "missing" for e in V6_VERIFY_K_AUDIT)
    assert all(not e["multi_token_kernel"] for e in V6_VERIFY_K_AUDIT)


# ---------------------------------------------------------------------------
# B. verify dispatch resolution + bench script audit mode
# ---------------------------------------------------------------------------


def test_resolve_verify_dispatch():
    for v in (2, 3, 5):
        d = resolve_verify_dispatch(v)
        assert d.mode == "native" and d.native_available
        assert d.missing_kernels == ()
    d6 = resolve_verify_dispatch(6)
    assert d6.mode == "sequential" and not d6.native_available
    assert len(d6.missing_kernels) == 5
    d_none = resolve_verify_dispatch(None)
    assert d_none.mode == "sequential"
    d_unk = resolve_verify_dispatch(99)
    assert d_unk.mode == "sequential" and d_unk.missing_kernels == ()


def _load_bench_module():
    spec = importlib.util.spec_from_file_location(
        "bench_verify_k_72l", REPO_ROOT / "tests" / "bench_verify_k_72l.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bench_resolve_verify_k_symbols():
    mod = _load_bench_module()
    res = mod.resolve_verify_k_symbols(6, [1, 4, 8, 16])
    assert res["dispatch"].mode == "sequential"
    assert len(res["missing"]) == 5
    syms = res["symbols"]
    components = set(mod.V6_K1_KERNEL_SYMBOLS)
    assert len(components) == 6
    for c in components:
        assert syms[(c, 1)] == mod.V6_K1_KERNEL_SYMBOLS[c], f"K=1 symbol for {c}"
        for k in (4, 8, 16):
            assert syms[(c, k)] is None, f"K={k} must be None (missing) for {c}"
    # v5 stays native: K>1 resolves to wired exports
    res5 = mod.resolve_verify_k_symbols(5, [1, 4])
    assert res5["dispatch"].mode == "native"
    for c in components:
        assert res5["symbols"][(c, 4)] is not None


def test_bench_script_v6_audit_subprocess():
    env = dict(os.environ)
    env["HIP_VISIBLE_DEVICES"] = ""
    env["ROCR_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "2"
    r = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tests" / "bench_verify_k_72l.py"),
            "--archive-version",
            "6",
            "--k-vals",
            "1,4,8",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert r.returncode == 0, f"rc={r.returncode}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}"
    out = r.stdout
    assert "VERIFY-K DISPATCH AUDIT" in out
    assert "MISSING" in out
    assert "sequential" in out.lower()
    assert out.count("MISSING") >= 5


# ---------------------------------------------------------------------------
# C. tlwu drafter auto-location + tiny roundtrip (torch)
# ---------------------------------------------------------------------------


def test_auto_locate_search_order():
    tmp = Path(tempfile.mkdtemp())
    models = tmp / "models"
    d = models / "dflash2-tlwu"
    d.mkdir(parents=True)
    real = d / "dflash2_tlwu_q3.bin"
    real.write_bytes(b"x")
    nc16 = models / "fake.nc16"
    nc16.write_bytes(b"y")
    # candidate 3: <nc16 parent>/dflash2-tlwu/dflash2_tlwu_q3.bin
    got = auto_locate_tlwu_q3(nc16_path=nc16)
    assert got == real, f"got {got}"
    # explicit_bin wins over everything
    other = tmp / "other.bin"
    other.write_bytes(b"z")
    got2 = auto_locate_tlwu_q3(nc16_path=nc16, explicit_bin=other)
    assert got2 == other
    # explicit_dir
    got3 = auto_locate_tlwu_q3(explicit_dir=d)
    assert got3 == real
    # nothing anywhere: monkeypatch module-level search roots to empty tmp
    empty = tmp / "empty"
    empty.mkdir()
    old_root, old_default = tlwu_spec.REPO_ROOT, tlwu_spec.DEFAULT_NC16_PATH
    try:
        tlwu_spec.REPO_ROOT = empty
        tlwu_spec.DEFAULT_NC16_PATH = empty / "none.nc16"
        got4 = auto_locate_tlwu_q3(nc16_path=empty / "none2.nc16")
        assert got4 is None
        paths = tlwu_search_paths(nc16_path=empty / "none2.nc16")
        assert len(paths) >= 2 and all(isinstance(p, Path) for p in paths)
    finally:
        tlwu_spec.REPO_ROOT, tlwu_spec.DEFAULT_NC16_PATH = old_root, old_default


def _make_tiny_tlwu(hidden=128, ffn=256, vocab=512, seed=42):
    """Tiny tlwu-architecture drafter (cribbed from tests/test_dflash2_tlwu.py)."""
    from engine.dflash2_drafter import DFlash2Config

    torch.manual_seed(seed)
    cfg = DFlash2Config(
        hidden_size=hidden,
        intermediate_size=ffn,
        num_hidden_layers=5,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=32,
        vocab_size=vocab,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        sliding_window=64,
        layer_types=("sliding_attention",) * 5,
        no_rope_layers=(),
        is_causal=True,
        block_size=8,
        conv_group_size=16,
        conv_kernel_size=2,
        mask_token_id=7,
        selector_rank=32,
        selector_top_k=16,
        tap_mode="readout",
        target_layer_ids=(5, 21, 39, 57, 72),
        arch="tlwu",
    )
    n_groups = hidden // cfg.conv_group_size
    w = {
        "fc.weight": (torch.randn(hidden, 5 * hidden) * 0.05).to(torch.bfloat16),
        "hidden_norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
    }
    for l in range(5):
        bk = torch.zeros(2, 2, hidden, dtype=torch.bfloat16)
        bk[:, 0, :] = 1.0
        bk[:, 1, :] = (torch.randn(2, hidden) * 0.02).to(torch.bfloat16)
        w[f"layers.{l}.input_layernorm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
        w[f"layers.{l}.post_attention_layernorm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
        w[f"layers.{l}.attention_conv.base_kernel"] = bk.clone()
        w[f"layers.{l}.attention_conv.kernel_projection.weight"] = (
            torch.randn(2 * 2 * n_groups, hidden) * 0.01
        ).to(torch.bfloat16)
        w[f"layers.{l}.mlp_conv.base_kernel"] = bk.clone()
        w[f"layers.{l}.mlp_conv.kernel_projection.weight"] = (
            torch.randn(2 * 2 * n_groups, hidden) * 0.01
        ).to(torch.bfloat16)
        w[f"layers.{l}.self_attn.q_proj.weight"] = (torch.randn(hidden, hidden) * 0.05).to(torch.bfloat16)
        w[f"layers.{l}.self_attn.k_proj.weight"] = (torch.randn(32, hidden) * 0.05).to(torch.bfloat16)
        w[f"layers.{l}.self_attn.v_proj.weight"] = (torch.randn(32, hidden) * 0.05).to(torch.bfloat16)
        w[f"layers.{l}.self_attn.o_proj.weight"] = (torch.randn(hidden, hidden) * 0.05).to(torch.bfloat16)
        w[f"layers.{l}.self_attn.q_norm.weight"] = torch.ones(32, dtype=torch.bfloat16)
        w[f"layers.{l}.self_attn.k_norm.weight"] = torch.ones(32, dtype=torch.bfloat16)
        w[f"layers.{l}.mlp.gate_proj.weight"] = (torch.randn(ffn, hidden) * 0.05).to(torch.bfloat16)
        w[f"layers.{l}.mlp.up_proj.weight"] = (torch.randn(ffn, hidden) * 0.05).to(torch.bfloat16)
        w[f"layers.{l}.mlp.down_proj.weight"] = (torch.randn(hidden, ffn) * 0.05).to(torch.bfloat16)
    return cfg, w


def _tiny_selector_tensors(cfg, vocab, seed=7):
    g = torch.Generator().manual_seed(seed)
    rank = cfg.selector_rank
    hidden = cfg.hidden_size
    return {
        "candidate_selector.hidden_projection.weight": (
            torch.randn(rank, hidden, generator=g) * 0.05
        ).to(torch.bfloat16),
        "candidate_selector.predecessor_codebook": (
            torch.randn(vocab, rank, generator=g) * 0.05
        ).to(torch.bfloat16),
        "candidate_selector.successor_codebook": (
            torch.randn(vocab, rank, generator=g) * 0.05
        ).to(torch.bfloat16),
    }


def _tiny_roundtrip(tmp):
    """Save a tiny drafter bin + selector safetensors, load via the real wire."""
    from engine.dflash2_drafter import save_dflash2_pruned_bin
    from safetensors.torch import save_file

    vocab = 512
    cfg, w = _make_tiny_tlwu(vocab=vocab)
    bin_path = tmp / "dflash2_tlwu_q3.bin"
    save_dflash2_pruned_bin(bin_path, cfg, w, "bf16", ffn_dim=cfg.intermediate_size)
    sel_path = tmp / "model.safetensors"
    save_file(_tiny_selector_tensors(cfg, vocab), str(sel_path))
    drafter, hdr = load_tlwu_q3_drafter(bin_path, selector_safetensors=sel_path)
    return cfg, drafter, hdr, vocab


def test_tiny_drafter_roundtrip_load():
    tmp = Path(tempfile.mkdtemp())
    cfg, drafter, hdr, vocab = _tiny_roundtrip(tmp)
    assert drafter.has_selector, "selector must attach from safetensors"
    assert drafter.cfg.hidden_size == cfg.hidden_size
    assert drafter.cfg.arch == "tlwu"
    assert hdr.get("quant_scheme") == "bf16"
    # selector keys must NOT be inside the packed bin (they come from safetensors)
    raw = (tmp / "dflash2_tlwu_q3.bin").read_bytes()
    assert b"candidate_selector" not in raw


def test_real_q3_g64_bin_auto_locate_and_size():
    """Auto-locate finds the real 164.85 MiB q3_g64 bin (no load)."""
    p = auto_locate_tlwu_q3()
    assert p is not None, "real tlwu q3 bin not auto-locatable on this host"
    assert p.name == "dflash2_tlwu_q3.bin"
    size = p.stat().st_size
    assert size == 172857976, f"expected 172857976 B (164.85 MiB), got {size}"
    assert (p.parent / "model.safetensors").is_file(), "selector safetensors missing"
    assert (p.parent / "config.json").is_file()


def test_real_q3_g64_bin_load():
    """Gated in main() on NC16_TEST_REAL_TLWU=1.

    Verified manually on this host (2026-12-26): the load path works end to end
    (hidden 3072, arch tlwu, selector attached, quant q3_g64) but peaks at
    3.18 GiB RSS (bf16-unpacked weights + 257 MiB selector codebooks + torch),
    OVER the 2.0 GiB CPU redline - which is exactly why this test stays gated
    off by default. It prints peak RSS instead of asserting on it.
    """
    p = auto_locate_tlwu_q3()
    assert p is not None
    drafter, hdr = load_tlwu_q3_drafter(p)
    assert drafter.cfg.hidden_size == 3072, drafter.cfg.hidden_size
    assert drafter.cfg.arch == "tlwu"
    assert drafter.has_selector, "real selector must attach from model.safetensors"
    assert hdr.get("quant_scheme") == "q3_g64", hdr.get("quant_scheme")
    import resource

    peak_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    print(f"  real drafter load peak RSS: {peak_gib:.2f} GiB (2.0 GiB CPU redline)", flush=True)


# ---------------------------------------------------------------------------
# D. TlwuSpeculativeDriver ingest/draft/truncate (torch, tiny drafter)
# ---------------------------------------------------------------------------


def _tiny_driver(tmp):
    cfg, drafter, hdr, vocab = _tiny_roundtrip(tmp)
    hidden = cfg.hidden_size
    g = torch.Generator().manual_seed(123)
    lm_head = (torch.randn(vocab, hidden, generator=g) * 0.05).to(torch.bfloat16)
    E = (np.random.RandomState(0).randn(vocab, hidden) * 0.02).astype(np.float32)

    def embed_fn(tid):
        return E[int(tid) % vocab]

    drv = TlwuSpeculativeDriver(
        drafter,
        lm_head,
        embed_fn=embed_fn,
        mask_token_id=cfg.mask_token_id,
        block=cfg.block_size,
        top_k=8,
    )
    return cfg, drv, vocab, hidden


def test_driver_ingest_draft_truncate():
    tmp = Path(tempfile.mkdtemp())
    cfg, drv, vocab, hidden = _tiny_driver(tmp)
    assert drv.tap_dim == hidden
    assert drv.context_len == 0
    rs = np.random.RandomState(1)
    for pos in range(3):
        x = rs.randn(TAP_SLOTS, hidden).astype(np.float32) * 0.02
        drv.ingest_taps(x, pos)
    assert drv.context_len == 3
    drafts = drv.draft(anchor_token_id=3, anchor_pos=3, k=4)
    assert len(drafts) == 4
    assert all(0 <= t < vocab for t in drafts)
    # deterministic: same context + anchor -> same drafts
    drafts2 = drv.draft(anchor_token_id=3, anchor_pos=3, k=4)
    assert drafts == drafts2
    # truncate rolls the context KV back
    drv.truncate_context(1)
    assert drv.context_len == 1
    drafts3 = drv.draft(anchor_token_id=3, anchor_pos=1, k=2)
    assert len(drafts3) == 2
    # reset clears everything
    drv.reset()
    assert drv.context_len == 0
    # shape validation
    expect_raises(
        ValueError,
        lambda: drv.ingest_taps(np.zeros((TAP_SLOTS, hidden + 1), dtype=np.float32), 0),
        contain="xnorm shape",
    )
    # k bounds
    expect_raises(ValueError, lambda: drv.draft(3, 0, 0))
    expect_raises(ValueError, lambda: drv.draft(3, 0, cfg.block_size))


# ---------------------------------------------------------------------------
# E. generate_speculative state machine (mocks, no torch)
# ---------------------------------------------------------------------------

from engine.model_engine import NemoChonkEngine, SamplingParams  # noqa: E402

VOCAB = 64


def f_greedy(tok, pos):
    """Deterministic stand-in for the target model's greedy argmax."""
    return (int(tok) * 31 + int(pos) * 17 + 5) % VOCAB


def true_chain(anchor, pos, k):
    """The draft chain that exactly matches the target's greedy argmax."""
    chain = []
    t = int(anchor)
    for j in range(int(k)):
        t = f_greedy(t, int(pos) + j)
        chain.append(t)
    return chain


def k1_reference(prompt, max_new):
    """Pure K=1 greedy: stepped (tok,pos) list + emitted outputs."""
    steps = [(int(tid), pos) for pos, tid in enumerate(prompt[:-1])]
    outs = []
    cur = int(prompt[-1])
    pos = len(prompt) - 1
    for _ in range(int(max_new)):
        steps.append((cur, pos))
        out = f_greedy(cur, pos)
        outs.append(out)
        cur = out
        pos += 1
    return steps, outs


class MockDecodeStep:
    def __init__(self, tap_dim=8):
        self.calls = []
        self.tap_dim = tap_dim

    def step_token(self, token_id, token_pos, abliterate=False, mode=0, cs_margin=0.0):
        self.calls.append((int(token_id), int(token_pos)))
        return f_greedy(token_id, token_pos), False, None, None

    def read_taps(self):
        x = np.zeros((TAP_SLOTS, self.tap_dim), dtype=np.float32)
        return x, np.zeros((28, 16), dtype=np.int32), np.zeros(8, dtype=np.int32)


class MockDriver:
    """Scripted drafter: policy(anchor, pos, k, call_idx) -> k draft tokens."""

    def __init__(self, policy, tap_dim=8):
        self.policy = policy
        self.tap_dim = tap_dim
        self.ingested = []
        self.draft_calls = []
        self.drafts_returned = []
        self.truncate_calls = []
        self.reset_count = 0
        self._ctx = 0

    def reset(self):
        self.reset_count += 1
        self._ctx = 0
        self.ingested.clear()

    @property
    def context_len(self):
        return self._ctx

    def ingest_taps(self, x, pos):
        assert np.asarray(x).shape == (TAP_SLOTS, self.tap_dim)
        self.ingested.append(int(pos))
        self._ctx += 1

    def truncate_context(self, keep):
        self.truncate_calls.append(int(keep))
        self._ctx = int(keep)

    def draft(self, anchor, pos, k):
        self.draft_calls.append((int(anchor), int(pos), int(k)))
        drafts = list(self.policy(int(anchor), int(pos), int(k), len(self.draft_calls)))
        assert len(drafts) == int(k), f"policy returned {len(drafts)} != k={k}"
        self.drafts_returned.append(drafts)
        return drafts

    def close(self):
        pass


def _bare_engine(driver, decode_step, draft_mode="tlwu", backend="loom_gpu", tap_capture=True):
    eng = object.__new__(NemoChonkEngine)
    eng.draft_mode = draft_mode
    eng.backend = backend
    eng.decode_step = decode_step
    eng.tap_capture = tap_capture
    eng._tlwu_driver = driver
    eng.tlwu_max_draft_k = 4
    eng.tlwu_lm_head_mode = "auto"
    eng.tlwu_bin_path = None
    eng.verify_dispatch = resolve_verify_dispatch(6)
    eng.abliteration = None
    eng.cache = None
    eng.token_history = []
    eng.seq_len = 0
    eng.total_tokens_decoded = 0
    eng.total_decode_sec = 0.0
    eng.max_rss_gib = 16.0
    eng._closed = True  # bare instance: keep __del__/close() a no-op
    eng.reset_state = lambda: None
    eng.assert_total_ram_within_cap = lambda tag="": (0.0, 0.0)
    return eng


def _params(max_tokens):
    return SamplingParams(max_tokens=max_tokens, stop_token_ids=())


def _run_spec(eng, prompt, max_tokens, max_draft_k=None):
    gen = eng.generate_speculative(prompt, _params(max_tokens), max_draft_k=max_draft_k)
    emitted = []
    last_stats = None
    for tok, stats in gen:
        emitted.append(int(tok))
        last_stats = stats
    return emitted, last_stats


def test_spec_all_accepted():
    prompt = [10, 11, 12]
    decode = MockDecodeStep()
    driver = MockDriver(lambda a, p, k, i: true_chain(a, p, k))
    eng = _bare_engine(driver, decode)
    emitted, stats = _run_spec(eng, prompt, 12)
    ref_steps, ref_outs = k1_reference(prompt, 12)
    assert emitted == ref_outs, f"emitted {emitted} != k1 {ref_outs}"
    assert decode.calls == ref_steps, "stepped sequence must equal pure K=1"
    assert driver.ingested == [pos for _t, pos in ref_steps]
    assert driver.truncate_calls == []
    assert stats.suffix_spec_steps == 3
    assert stats.suffix_spec_drafted == 9  # k = 4 + 4 + 1
    assert stats.suffix_spec_accepted_draft == 9
    assert stats.completion_tokens == 12
    assert driver.reset_count == 1


def test_spec_mismatch_correction():
    prompt = [10, 11, 12]
    wrong_holder = {}

    def policy(a, p, k, i):
        chain = true_chain(a, p, k)
        if i == 2 and k >= 2:
            wrong = (chain[1] + 7) % VOCAB
            assert wrong != chain[1]
            wrong_holder["wrong"] = wrong
            chain[1] = wrong
        return chain

    decode = MockDecodeStep()
    driver = MockDriver(policy)
    eng = _bare_engine(driver, decode)
    emitted, stats = _run_spec(eng, prompt, 8)
    ref_steps, ref_outs = k1_reference(prompt, 8)
    assert emitted == ref_outs, f"emitted {emitted} != k1 {ref_outs}"
    assert decode.calls == ref_steps
    wrong = wrong_holder["wrong"]
    stepped_tokens = [t for t, _p in decode.calls]
    assert wrong not in stepped_tokens, "rejected draft must never be stepped"
    assert driver.truncate_calls == [], "rollback-free path must not truncate"
    # iteration 2 accepted only draft[0]; correction emitted; next anchor = correction
    assert len(driver.draft_calls) == 2
    anchor2, pos2, k2 = driver.draft_calls[1]
    assert k2 == 2
    # the correction token (k1 out at the mismatch position) is the next anchor
    # iteration 3 is the K=1 tail (remaining == 1), so no third draft call
    assert stats.suffix_spec_drafted == 4 + 2
    assert stats.suffix_spec_accepted_draft == 4 + 1


def test_spec_equivalence_vs_pure_k1():
    """Alternating true/wrong draft policies over 40 tokens: the emitted
    sequence must be IDENTICAL to pure K=1 greedy and every stepped token
    must lie on the K=1 trajectory (rollback-free, bit-exact)."""
    prompt = [10, 11, 12]

    def policy(a, p, k, i):
        chain = true_chain(a, p, k)
        if i % 2 == 0:  # even iterations: all-wrong drafts
            chain = [(t + 1 + j) % VOCAB for j, t in enumerate(chain)]
        return chain

    decode = MockDecodeStep()
    driver = MockDriver(policy)
    eng = _bare_engine(driver, decode)
    emitted, stats = _run_spec(eng, prompt, 40)
    ref_steps_long, ref_outs_long = k1_reference(prompt, 40 + 8)
    assert emitted == ref_outs_long[:40], "emitted sequence diverged from pure K=1"
    stepped = decode.calls
    assert stepped == ref_steps_long[: len(stepped)], "stepped off the K=1 trajectory"
    assert len(stepped) <= len(ref_steps_long)
    assert driver.ingested == [pos for _t, pos in stepped]
    assert driver.truncate_calls == []
    # stats consistency with the mock's own records
    expected_drafted = sum(k for _a, _p, k in driver.draft_calls)
    assert stats.suffix_spec_drafted == expected_drafted
    expected_accepted = 0
    for (a, p, k), drafts in zip(driver.draft_calls, driver.drafts_returned):
        truth = true_chain(a, p, k)
        acc = 0
        for d, t in zip(drafts, truth):
            if d == t:
                acc += 1
            else:
                break
        expected_accepted += acc
    assert stats.suffix_spec_accepted_draft == expected_accepted
    assert stats.completion_tokens == 40
    assert eng.total_tokens_decoded == 40


def test_spec_error_paths():
    prompt = [10, 11, 12]

    def make(**kw):
        decode = MockDecodeStep()
        driver = MockDriver(lambda a, p, k, i: true_chain(a, p, k))
        return _bare_engine(driver, decode, **kw)

    # draft_mode != tlwu
    eng = make(draft_mode="off")
    expect_raises(
        RuntimeError,
        lambda: next(eng.generate_speculative(prompt, _params(4))),
        contain="draft_mode='tlwu'",
    )
    # backend != loom_gpu
    eng = make(backend="cpu_mock")
    expect_raises(
        RuntimeError,
        lambda: next(eng.generate_speculative(prompt, _params(4))),
        contain="loom_gpu",
    )
    # stochastic sampling not wired
    eng = make()
    expect_raises(
        ValueError,
        lambda: next(
            eng.generate_speculative(
                prompt, SamplingParams(max_tokens=4, temperature=0.7, stop_token_ids=())
            )
        ),
        contain="temperature",
    )
    # tap capture required
    eng = make(tap_capture=False)
    expect_raises(
        RuntimeError,
        lambda: next(eng.generate_speculative(prompt, _params(4))),
        contain="tap_capture",
    )
    # empty prompt
    eng = make()
    expect_raises(ValueError, lambda: next(eng.generate_speculative([], _params(4))))


# ---------------------------------------------------------------------------
# F. v5 zero-regression + v6 fallback wiring (fake .nc16 headers, cpu_mock)
# ---------------------------------------------------------------------------


class FakeUring:
    """pread-based stand-in for engine.archive.UringReader (no io_uring)."""

    def __init__(self, path, *a, **k):
        self.fd = os.open(str(path), os.O_RDONLY)

    def read_bytes(self, off, n):
        return os.pread(self.fd, n, off)

    def read_into_ptr(self, off, ptr, n):
        buf = os.pread(self.fd, n, off)
        ctypes.memmove(ptr, buf, n)
        return n

    def close(self):
        os.close(self.fd)


def _make_fake_nc16(path, version):
    from engine.archive import (
        NC16_MAGIC,
        NC16_TABLE_LOG,
        NC16_TABLE_LOG_V6,
        Nc16GlobalHeader,
    )

    h = Nc16GlobalHeader()
    ctypes.memmove(ctypes.addressof(h), NC16_MAGIC, 8)
    h.version = version
    h.header_bytes = 4096
    h.table_log = NC16_TABLE_LOG_V6 if version == 6 else NC16_TABLE_LOG
    h.page_align = 4096
    h.n_layers = 1
    b = bytes(h)
    assert len(b) == 4096 and b[:8] == NC16_MAGIC
    Path(path).write_bytes(b)
    return Path(path)


def _cpu_mock_engine(**kw):
    kw.setdefault("backend", "cpu_mock")
    kw.setdefault("expert_cache_gib", 0.25)
    kw.setdefault("enable_warm_prefill", False)
    return NemoChonkEngine(**kw)


def test_v5_normalization_unchanged():
    eng = _cpu_mock_engine(nc16_path=None)
    try:
        assert eng.draft_mode == "off"
        assert eng.enable_suffix_spec is False
        assert eng.verify_dispatch is None  # no archive -> no dispatch resolution
    finally:
        eng.close()
    eng = _cpu_mock_engine(nc16_path=None, enable_suffix_spec=True)
    try:
        assert eng.draft_mode == "suffix"
        assert eng.enable_suffix_spec is True
    finally:
        eng.close()
    # tlwu without an archive is a hard error
    expect_raises(
        ValueError,
        lambda: _cpu_mock_engine(nc16_path=None, draft_mode="tlwu"),
        contain="tlwu",
    )


def test_v5_archive_suffix_stays_native():
    import engine.archive as AR

    tmp = Path(tempfile.mkdtemp())
    v5 = _make_fake_nc16(tmp / "fake_v5.nc16", 5)
    old = AR.UringReader
    AR.UringReader = FakeUring
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            eng = _cpu_mock_engine(nc16_path=v5, draft_mode="suffix")
            try:
                assert eng.enable_suffix_spec is True, "v5 suffix spec must stay enabled"
                assert eng._v6_spec_fallback is False
                assert eng.verify_dispatch is not None
                assert eng.verify_dispatch.mode == "native"
                assert eng.verify_dispatch.archive_version == 5
                assert len(w) == 0, f"unexpected warnings: {[str(x.message) for x in w]}"
            finally:
                eng.close()
    finally:
        AR.UringReader = old


def test_v6_archive_suffix_falls_back_with_warning():
    import engine.archive as AR

    tmp = Path(tempfile.mkdtemp())
    v6 = _make_fake_nc16(tmp / "fake_v6.nc16", 6)
    old = AR.UringReader
    AR.UringReader = FakeUring
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            eng = _cpu_mock_engine(nc16_path=v6, draft_mode="suffix")
            try:
                assert eng.enable_suffix_spec is False
                assert eng._v6_spec_fallback is True
                assert eng.verify_dispatch.mode == "sequential"
                assert len(eng.verify_dispatch.missing_kernels) == 5
                assert any(issubclass(x.category, RuntimeWarning) for x in w), (
                    "v6 suffix must warn about the missing verify kernels"
                )
                assert any("verify" in str(x.message) for x in w)
            finally:
                eng.close()
    finally:
        AR.UringReader = old


def test_v6_tlwu_mode_wiring_and_locate_error():
    import engine.archive as AR

    tmp = Path(tempfile.mkdtemp())
    v6 = _make_fake_nc16(tmp / "fake_v6.nc16", 6)
    old_uring = AR.UringReader
    old_root, old_default = tlwu_spec.REPO_ROOT, tlwu_spec.DEFAULT_NC16_PATH
    AR.UringReader = FakeUring
    empty = tmp / "empty"
    empty.mkdir()
    tlwu_spec.REPO_ROOT = empty
    tlwu_spec.DEFAULT_NC16_PATH = empty / "none.nc16"
    try:
        eng = _cpu_mock_engine(
            nc16_path=v6, draft_mode="tlwu", tlwu_bin_path=str(empty / "nope.bin")
        )
        try:
            assert eng.draft_mode == "tlwu"
            assert eng.enable_suffix_spec is False, "tlwu must not enable suffix spec"
            assert eng.verify_dispatch.mode == "sequential"
            assert eng._tlwu_driver is None, "driver must be lazy"
            # cpu_mock does not force tap capture (loom_gpu-only feature)
            assert eng.tap_capture is False
            # auto-locate failure lists the searched paths
            expect_raises(
                FileNotFoundError,
                lambda: eng._ensure_tlwu_driver(),
                contain="searched",
            )
        finally:
            eng.close()
    finally:
        AR.UringReader = old_uring
        tlwu_spec.REPO_ROOT, tlwu_spec.DEFAULT_NC16_PATH = old_root, old_default


# ---------------------------------------------------------------------------
# G. slot-4 tap parity validator (torch)
# ---------------------------------------------------------------------------


def test_slot4_parity_validator_deterministic():
    dim, vocab = 4, 8
    # W[i] = onehot(i % dim) * (1 + 0.1 i): row e_j * c has argmax j + dim
    W = np.zeros((vocab, dim), dtype=np.float32)
    for i in range(vocab):
        W[i, i % dim] = 1.0 + 0.1 * i
    lm_head = torch.from_numpy(W)
    x = np.zeros((dim, dim), dtype=np.float32)
    for j in range(dim):
        x[j, j] = 2.0
    # row j's next token must be j + dim (largest i with i % dim == j)
    next_ids = [0, 4, 5, 6, 7]
    res = validate_slot4_parity(x, lm_head, next_ids, dim=dim)
    assert res["checked"] == dim, res
    assert res["match"] == dim, res
    assert res["rate"] == 1.0
    assert res["exact_head"] is True
    # scrambled expectations -> zero matches
    bad = [0, 0, 0, 0, 0]
    res2 = validate_slot4_parity(x, lm_head, bad, dim=dim)
    assert res2["checked"] == dim and res2["match"] == 0 and res2["rate"] == 0.0
    # shape validation
    expect_raises(
        ValueError,
        lambda: validate_slot4_parity(np.zeros((2, dim + 1), dtype=np.float32), lm_head, next_ids, dim=dim),
        contain="xnorm_slot4 shape",
    )


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------


def main():
    print(f"torch available: {TORCH_OK}" + ("" if TORCH_OK else f" ({TORCH_ERR})"), flush=True)
    tests = [
        ("A1 tap_guard_order_zero_overhead", test_tap_guard_order_zero_overhead),
        ("A2 tap_slot_mapping", test_tap_slot_mapping),
        ("A3 slot4_capture_site", test_slot4_capture_site),
        ("A4 tap_call_sites_count", test_tap_call_sites_count),
        ("A5 aux_layout_and_alloc_gated", test_aux_layout_and_alloc_gated),
        ("A6 read_taps_guard_and_valid_mask", test_read_taps_guard_and_valid_mask),
        ("A7 valid_mask_lifecycle", test_valid_mask_lifecycle),
        ("A8 tap_kernel_pure_f32_copy", test_tap_kernel_pure_f32_copy),
        ("A9 v6_verify_kernels_missing", test_v6_verify_kernels_missing),
        ("B1 resolve_verify_dispatch", test_resolve_verify_dispatch),
        ("B2 bench_resolve_verify_k_symbols", test_bench_resolve_verify_k_symbols),
        ("B3 bench_script_v6_audit_subprocess", test_bench_script_v6_audit_subprocess),
        ("C1 auto_locate_search_order", test_auto_locate_search_order),
        ("C2 real_q3_g64_bin_auto_locate_and_size", test_real_q3_g64_bin_auto_locate_and_size),
        ("E1 spec_all_accepted", test_spec_all_accepted),
        ("E2 spec_mismatch_correction", test_spec_mismatch_correction),
        ("E3 spec_equivalence_vs_pure_k1", test_spec_equivalence_vs_pure_k1),
        ("E4 spec_error_paths", test_spec_error_paths),
        ("F1 v5_normalization_unchanged", test_v5_normalization_unchanged),
        ("F2 v5_archive_suffix_stays_native", test_v5_archive_suffix_stays_native),
        ("F3 v6_archive_suffix_falls_back_with_warning", test_v6_archive_suffix_falls_back_with_warning),
        ("F4 v6_tlwu_mode_wiring_and_locate_error", test_v6_tlwu_mode_wiring_and_locate_error),
    ]
    torch_tests = [
        ("C3 tiny_drafter_roundtrip_load", test_tiny_drafter_roundtrip_load),
        ("C4 real_q3_g64_bin_load", test_real_q3_g64_bin_load),
        ("D1 driver_ingest_draft_truncate", test_driver_ingest_draft_truncate),
        ("G1 slot4_parity_validator_deterministic", test_slot4_parity_validator_deterministic),
    ]
    for name, fn in tests:
        check(name, fn)
    if TORCH_OK:
        for name, fn in torch_tests:
            if name == "C4 real_q3_g64_bin_load" and os.environ.get("NC16_TEST_REAL_TLWU") != "1":
                skip(name, "set NC16_TEST_REAL_TLWU=1 to run (RSS-heavy)")
                continue
            check(name, fn)
    else:
        for name, _fn in torch_tests:
            skip(name, f"torch unavailable: {TORCH_ERR}")
    print(f"\n== {len(PASS)} passed, {len(FAIL)} failed, {len(SKIP)} skipped ==", flush=True)
    for name, err in FAIL:
        print(f"  FAILED: {name}: {err}", flush=True)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
