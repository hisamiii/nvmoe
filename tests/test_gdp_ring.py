#!/usr/bin/env python3
"""CPU-only Python verification & benchmark suite for the 2-level GDP Ring Buffer.

Exercises the Python ctypes bridge (`engine/radix_prefix.py`) against
`runtime/build/libnc16_suffix_radix.so`:
  1. Level-1 `GdpSpecRing` 0-ULP `memcmp == 0` parity for every `a in 0..K`
     (`K = 1..16`) in both FP32 and BF16 modes vs `K=1` sequential ground truth.
  2. Numerical proof: forward-replay from `S_pre` (`0`-ULP) vs algebraic
     reverse-step (`1/alpha` & `1/(1-beta)` blowup + rounding drift).
  3. Level-2 `GdpEditRing` short-invalidation prompt edits at offsets
     `-1, -17, -64, -129, -512` across a `4,096`-token context, both from hot
     RAM ring AND after forced `O_DIRECT` SSD spill (`0`-ULP `memcmp == 0`).
  4. 1,050+ ring wrap stress test proving `0` memory leaks, `0` SSD spill block
     leaks, `0` DSA KV page leaks, and strict `<= 64.0 MiB` combined RAM cap.
  5. Opt-in `NemoChonkEngine(..., enable_gdp_ring=True)` integration smoke check
     (CPU-only `cpu_mock` backend, zero `/dev/kfd` or `/dev/accel/accel0` access).
"""

from __future__ import annotations

import os
import resource
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.radix_prefix import (  # noqa: E402
    DEFAULT_GDP_STATE_BYTES,
    GDP_PREC_BF16,
    GDP_PREC_FP32,
    RADIX_COMPRESS_AUTO,
    DsaPageHandle,
    GdpEditRing,
    GdpEditRingConfig,
    GdpSpecRing,
    GdpSpecRingConfig,
)


def _peak_rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def _make_deltas(
    rng: np.random.Generator,
    cfg: GdpSpecRingConfig,
    alpha_range: tuple[float, float] = (0.05, 0.99),
    beta_range: tuple[float, float] = (0.05, 0.95),
):
    k = rng.normal(0.0, 0.5, size=(cfg.n_layers, cfg.n_heads, cfg.n_hh, cfg.k_dim)).astype(np.float32)
    k /= np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + 1e-6)
    v = rng.normal(0.0, 0.5, size=(cfg.n_layers, cfg.n_heads, cfg.n_hh, cfg.v_dim)).astype(np.float32)
    alpha = rng.uniform(alpha_range[0], alpha_range[1], size=(cfg.n_layers, cfg.n_heads)).astype(np.float32)
    beta = rng.uniform(beta_range[0], beta_range[1], size=(cfg.n_layers, cfg.n_heads, cfg.n_hh)).astype(np.float32)
    return k, v, alpha, beta


def test_spec_ring_parity_all_k() -> None:
    rng = np.random.default_rng(2026)
    for prec_name, prec in (("FP32", GDP_PREC_FP32), ("BF16", GDP_PREC_BF16)):
        cfg = GdpSpecRingConfig(
            n_layers=4,
            n_heads=4,
            n_hh=3,
            k_dim=32,
            v_dim=16,
            conv_width=3,
            max_k=16,
            state_precision=prec,
            delta_precision=prec,
            replay_threads=4,
        )
        with GdpSpecRing(cfg) as ring:
            sbytes = ring.state_bytes
            init = rng.integers(0, 256, size=sbytes, dtype=np.uint8)
            if prec == GDP_PREC_FP32:
                init = rng.normal(0.0, 0.25, size=sbytes // 4).astype(np.float32).view(np.uint8)
            else:
                f = rng.normal(0.0, 0.25, size=sbytes // 2).astype(np.float32)
                init = (f.view(np.uint32) >> 16).astype(np.uint16).view(np.uint8)

            deltas = [_make_deltas(rng, cfg) for _ in range(16)]
            gt = [init.copy()]
            for t in range(16):
                nxt = gt[-1].copy()
                ring.apply_direct(nxt, *deltas[t])
                gt.append(nxt)

            checked = 0
            for K in range(1, 17):
                for a in range(0, K + 1):
                    live = init.copy()
                    ring.begin_spec_step(live)
                    for t in range(K):
                        ring.step_and_record(live, *deltas[t])
                    ring.commit_or_rollback(live, a, K)
                    assert np.array_equal(live, gt[a]), f"0-ULP drift at {prec_name} K={K}, a={a}"
                    checked += 1

            st = ring.stats()
            assert st.fast_path_commits == 16
            assert st.rollback_zero_accept == 16
            print(f"[PASS] Py Test 1 ({prec_name}): {checked}/152 (K=1..16, a=0..K) 0-ULP exact!")


def test_forward_replay_vs_algebraic_reverse() -> None:
    rng = np.random.default_rng(777)
    cfg = GdpSpecRingConfig(
        n_layers=2,
        n_heads=4,
        n_hh=3,
        k_dim=32,
        v_dim=16,
        conv_width=0,
        max_k=4,
        state_precision=GDP_PREC_FP32,
        delta_precision=GDP_PREC_FP32,
        replay_threads=2,
    )
    with GdpSpecRing(cfg) as ring:
        s0 = rng.normal(0.0, 0.25, size=ring.state_bytes // 4).astype(np.float32).view(np.uint8)
        d0 = _make_deltas(rng, cfg, alpha_range=(1e-3, 0.05), beta_range=(0.85, 0.98))
        d1 = _make_deltas(rng, cfg, alpha_range=(1e-3, 0.05), beta_range=(0.85, 0.98))

        gt1 = s0.copy()
        ring.apply_direct(gt1, *d0)

        live = s0.copy()
        ring.begin_spec_step(live)
        ring.step_and_record(live, *d0)
        ring.step_and_record(live, *d1)

        alg = live.copy()
        max_amp = ring.algebraic_reverse_step(alg, 1)

        fwd = live.copy()
        ring.commit_or_rollback(fwd, 1, 2)

        assert np.array_equal(fwd, gt1), "forward replay must be 0-ULP exact"
        max_err = float(np.max(np.abs(alg.view(np.float32) - gt1.view(np.float32))))
        assert max_amp > 10.0 and max_err > 1e-6
        print(
            f"[PASS] Py Test 2 (Replay vs Reverse): fwd_err=0.0 vs "
            f"alg_reverse max_err={max_err:.3e} (max_amp={max_amp:.1f}x)"
        )


def test_edit_ring_4096_short_invalidations() -> None:
    rng = np.random.default_rng(922)
    with tempfile.TemporaryDirectory(prefix="gdp_edit_py_") as td:
        spill_path = str(Path(td) / "edit_ring_spill.bin")
        ecfg = GdpEditRingConfig(
            stride_tokens=64,
            ring_slots=16,
            max_ram_bytes=32 * 1024 * 1024,
            max_spill_bytes=512 * 1024 * 1024,
            spill_path=spill_path,
            spill_use_o_direct=True,
            compression_mode=RADIX_COMPRESS_AUTO,
            verify_crc_on_restore=True,
            codec_threads=8,
        )
        with GdpEditRing(ecfg) as ring:
            total_len = 4096
            base_tokens = rng.integers(10, 32000, size=total_len, dtype=np.int32)
            gdp_bytes = DEFAULT_GDP_STATE_BYTES  # 15.09 MiB BF16 32L

            # Pre-make a compressible realistic BF16 base state and perturb per step
            f_base = rng.normal(0.0, 0.25, size=gdp_bytes // 2).astype(np.float32)
            f_base[::4] = 0.0
            base_u16 = (f_base.view(np.uint32) >> 16).astype(np.uint16)

            saved_states: dict[int, bytes] = {}
            saved_handles: dict[int, list[DsaPageHandle]] = {}

            for step in range(1, 65):
                tok_pos = step * 64
                buf = base_u16.copy()
                buf[0] = np.uint16(step)
                buf[step * 17] = np.uint16(step ^ 0x5A5A)
                raw_u8 = buf.view(np.uint8)
                hs = [
                    DsaPageHandle(layer_id=l, page_index=step, ssd_offset=(step * 8 + l) * 4096, valid_tokens=64)
                    for l in range(8)
                ]
                ring.record_checkpoint(base_tokens[:tok_pos], raw_u8, hs, gdp_precision=GDP_PREC_BF16)
                if step >= 49:
                    saved_states[step] = raw_u8.tobytes()
                    saved_handles[step] = hs

            offsets = (-1, -17, -64, -129, -512)
            ram_ms: list[float] = []
            for off in offsets:
                edited = base_tokens.copy()
                edit_idx = total_len + off
                edited[edit_idx] ^= 0x3333
                exp_snap = (edit_idx // 64) * 64
                exp_step = exp_snap // 64
                snap, out_gdp, out_hs = ring.restore_for_edited_prompt(edited)
                assert snap.found and snap.snapped_tokens == exp_snap
                assert snap.replay_tokens == total_len - exp_snap
                assert out_gdp.tobytes() == saved_states[exp_step]
                assert out_hs == saved_handles[exp_step]
                if not snap.from_ssd_spill:
                    ram_ms.append(snap.restore_ms)

            # Force all to O_DIRECT SSD spill and re-verify all 5 edit offsets!
            spilled = ring.force_spill_all()
            assert spilled >= 1
            ssd_ms: list[float] = []
            for off in offsets:
                edited = base_tokens.copy()
                edit_idx = total_len + off
                edited[edit_idx] ^= 0x7777
                exp_snap = (edit_idx // 64) * 64
                exp_step = exp_snap // 64
                snap, out_gdp, out_hs = ring.restore_for_edited_prompt(edited)
                assert snap.found and snap.from_ssd_spill
                assert snap.snapped_tokens == exp_snap
                assert out_gdp.tobytes() == saved_states[exp_step]
                assert out_hs == saved_handles[exp_step]
                ssd_ms.append(snap.restore_ms)

            st = ring.stats()
            assert st.crc_errors == 0
            assert st.peak_ram_bytes <= 32 * 1024 * 1024
            print(
                f"[PASS] Py Test 3 (EditRing 4096-tok -1,-17,-64,-129,-512): "
                f"ram_avg={np.mean(ram_ms) if ram_ms else 0.0:.2f} ms, "
                f"ssd_avg={np.mean(ssd_ms):.2f} ms, peak_ram={st.peak_ram_mib:.2f} MiB <= 32.0 MiB"
            )


def test_1050_wrap_stress_and_64mib_cap() -> None:
    with tempfile.TemporaryDirectory(prefix="gdp_stress_py_") as td:
        spill_path = str(Path(td) / "stress_spill.bin")
        with (
            GdpSpecRing(
                GdpSpecRingConfig(
                    n_layers=32,
                    max_k=16,
                    state_precision=GDP_PREC_BF16,
                    delta_precision=GDP_PREC_BF16,
                )
            ) as spec_ring,
            GdpEditRing(
                GdpEditRingConfig(
                    stride_tokens=64,
                    ring_slots=16,
                    max_ram_bytes=32 * 1024 * 1024,
                    max_spill_bytes=256 * 1024 * 1024,
                    spill_path=spill_path,
                    spill_use_o_direct=True,
                )
            ) as edit_ring,
        ):
            baseline_ram_bytes = edit_ring.stats().resident_ram_bytes
            payload = np.zeros(512 * 1024, dtype=np.uint8)
            for w in range(1066):
                toks = np.arange(w * 1000, w * 1000 + 64, dtype=np.int32)
                payload[0] = w & 0xFF
                payload[1] = (w >> 8) & 0xFF
                hs = [
                    DsaPageHandle(layer_id=l, page_index=w, ssd_offset=(w * 8 + l) * 4096, valid_tokens=64)
                    for l in range(8)
                ]
                edit_ring.record_checkpoint(toks, payload, hs, gdp_precision=GDP_PREC_BF16)
                if (w % 32) == 31:
                    edit_ring.force_spill_all()

            st = edit_ring.stats()
            combined_mib = (spec_ring.total_ram_bytes + st.peak_ram_bytes) / (1024.0 * 1024.0)
            assert st.ring_wraps == 1050
            assert st.live_slots == 16
            assert st.live_kv_pages <= 16 * 8
            assert combined_mib <= 64.0
            assert st.crc_errors == 0

            edit_ring.clear()
            st_clr = edit_ring.stats()
            assert st_clr.live_kv_pages == 0
            assert st_clr.ssd_bytes_used == 0
            assert st_clr.resident_ram_bytes == baseline_ram_bytes
            print(
                f"[PASS] Py Test 4 (1,050-wrap stress): combined={combined_mib:.2f} MiB <= 64.0 MiB, "
                f"post-clear kv=0, ssd=0, ram_delta=0 B (0 leaks!)"
            )


def test_engine_opt_in_hook() -> None:
    from engine.model_engine import NemoChonkEngine

    with tempfile.TemporaryDirectory(prefix="nc16_gdp_hook_") as td:
        eng = NemoChonkEngine(
            backend="cpu_mock",
            state_dir=td,
            enable_warm_prefill=False,
            enable_gdp_ring=True,
            gdp_edit_ring_stride=64,
            gdp_edit_ring_slots=16,
            gdp_edit_ring_ram_mib=32,
        )
        try:
            assert eng.gdp_spec_ring is not None
            assert eng.gdp_edit_ring is not None
            rep = eng.memory_budget_breakdown()
            assert "gdp_ring_ram_mib" in rep
            assert rep["gdp_ring_ram_mib"] <= 64.0
            print(
                f"[PASS] Py Test 5 (NemoChonkEngine opt-in hook): "
                f"gdp_ring_ram_mib={rep['gdp_ring_ram_mib']:.2f} MiB <= 64.0 MiB"
            )
        finally:
            eng.close()


def main() -> int:
    os.environ["HIP_VISIBLE_DEVICES"] = ""
    os.environ["ROCR_VISIBLE_DEVICES"] = ""
    test_spec_ring_parity_all_k()
    test_forward_replay_vs_algebraic_reverse()
    test_edit_ring_4096_short_invalidations()
    test_1050_wrap_stress_and_64mib_cap()
    test_engine_opt_in_hook()
    print(f"ALL 5 PYTHON GDP RING BUFFER TESTS PASSED! peak_rss={_peak_rss_gib():.3f} GiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
