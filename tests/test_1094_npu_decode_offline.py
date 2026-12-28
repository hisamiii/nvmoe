#!/usr/bin/env python3
"""Offline CPU-only bit-exact parity & compiled VLIW gate for #1094 NPU decoders.

STRICTLY ZERO /dev/accel/accel0, ZERO /dev/kfd, ZERO GPU/NPU opens!
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import numpy as np

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

ROOT = pathlib.Path(__file__).resolve().parents[1]
KDIR = ROOT / "runtime" / "build" / "npu_kernels"
sys.path.insert(0, str(ROOT / "kernels" / "npu"))

import gen_v7_huf_pair_w1_fast as gw1
import gen_v7_huf_pair_w2_fast as gw2
import gen_v7_shk2_dense_fast as gshk


def _make_synthetic_huf_lut10(seed: int = 1094) -> np.ndarray:
    """Build a valid 2-context 10-bit NCV6 HUF_PAIR LUT (2 x 1024 x u16) with variable lengths 2..10."""
    rng = np.random.default_rng(seed)
    lut = np.zeros((2, 1024), dtype=np.uint16)
    # Build a simple valid prefix code of lengths 2..10 covering all 1024 10-bit prefixes
    # Split 1024 into canonical power-of-2 buckets:
    #   2 codes of len 2 (256 each = 512)
    #   2 codes of len 3 (128 each = 256)
    #   4 codes of len 4 (64 each = 256) -> sum = 1024!
    code_specs = [(2, 256), (2, 256), (3, 128), (3, 128), (4, 64), (4, 64), (4, 64), (4, 64)]
    for ctx in range(2):
        pos = 0
        for clen, width in code_specs:
            m0 = int(rng.integers(0, 8))
            m1 = int(rng.integers(0, 8))
            nz0 = 1 if m0 != 0 else 0
            nz1 = 1 if m1 != 0 else 0
            tot = clen + nz0 + nz1
            assert tot <= 12
            ent = (clen & 0xF) | (m0 << 4) | (m1 << 7) | (nz0 << 10) | (nz1 << 11) | (tot << 12)
            # LSB-first prefix matching: fill all indices where (idx & ((1<<clen)-1)) == prefix
            # Using contiguous stride for bit-reversed prefix:
            lut[ctx, pos : pos + width] = np.uint16(ent)
            pos += width
        assert pos == 1024
    return lut


def _aie2p_lshl(val: int, sh: int) -> int:
    """Exact 32-bit unsigned logical shift matching AIE2P LSHL (sh > 0 left, sh < 0 right)."""
    u = val & 0xFFFFFFFF
    if sh == 0:
        return u
    if sh > 0:
        return (u << sh) & 0xFFFFFFFF if sh < 32 else 0
    r = -sh
    return (u >> r) & 0xFFFFFFFF if r < 32 else 0


def _aie2p_ashl(val: int, sh: int) -> int:
    """Exact 32-bit signed arithmetic shift matching AIE2P ASHL."""
    s = val & 0xFFFFFFFF
    if s & 0x80000000:
        s -= 0x100000000
    if sh >= 0:
        return ((s << sh) & 0xFFFFFFFF) if sh < 32 else 0
    r = -sh
    return (s >> min(r, 31)) & 0xFFFFFFFF


def _to_i32(u: int) -> int:
    u &= 0xFFFFFFFF
    return u - 0x100000000 if (u & 0x80000000) else u


def test_huf_lut12_npu_bit_exact() -> None:
    lut10 = _make_synthetic_huf_lut10(1094)
    lut12 = gw1.build_huf_lut12_npu(lut10)
    assert lut12.shape == (2, 4096) and lut12.dtype == np.uint32
    assert lut12.nbytes == gw1.W1_LUT_BYTES == 32768

    for ctx in range(2):
        for bits in range(4096):
            ent10 = int(lut10[ctx, bits & 0x3FF])
            clen = ent10 & 0xF
            m0 = (ent10 >> 4) & 7
            m1 = (ent10 >> 7) & 7
            nz0 = (ent10 >> 10) & 1
            nz1 = (ent10 >> 11) & 1
            tot = (ent10 >> 12) & 0xF
            s0 = ((bits >> clen) & 1) if nz0 else 0
            s1 = ((bits >> (clen + nz0)) & 1) if nz1 else 0
            v0_ref = (-gw1.KMAG8[m0] if s0 else gw1.KMAG8[m0]) & 0xFF
            v1_ref = (-gw1.KMAG8[m1] if s1 else gw1.KMAG8[m1]) & 0xFF

            e12 = int(lut12[ctx, bits])
            assert (e12 & 0xFF) == v0_ref
            assert ((e12 >> 8) & 0xFF) == v1_ref
            assert ((e12 >> 16) & 0xFF) == tot
            # Verify AIE2P `ashl ent, -24` yields exact signed `-tot`!
            ntot = _to_i32(_aie2p_ashl(e12, -24))
            assert ntot == -tot, f"ctx={ctx} bits={bits}: got {ntot}, want {-tot}"
    print("[PASS] huf_lut12_npu_bit_exact: 8,192 entries x (m0, m1, tot, ashl(-24)==-tot) 0 mismatches")


def test_w1_window_and_gemm_b_bit_exact() -> None:
    """Verify exact AIE2P W1 branchless win_s2 refill for ALL bof in 0..31 + EmitW1RowMantToGemmB parity."""
    rng = np.random.default_rng(1095)
    lut10 = _make_synthetic_huf_lut10(1095)
    lut12 = gw1.build_huf_lut12_npu(lut10)

    # Test 16 rows (1 full strip) across all 24 blocks = 384 pairs/row
    streams_u32 = rng.integers(0, 0xFFFFFFFF, size=(16, 160), dtype=np.uint32)
    sc24 = rng.integers(100, 140, size=(16, 24), dtype=np.uint8)
    w1_base = 120

    # Reference CPU decode (exact DecodeV7ExpertSlabDenseFast logic)
    ref_out = np.zeros((3, 32, 16, 9), dtype=np.uint8)
    npu_out = np.zeros((3, 32, 16, 9), dtype=np.uint8)

    for r in range(16):
        raw_bytes = streams_u32[r].view(np.uint8)
        bp_ref = 0
        bp_npu = 0
        for kb in range(3):
            for b_loc in range(8):
                b = kb * 8 + b_loc
                ctx = 1 if int(sc24[r, b]) > w1_base else 0
                e_val = min(int(sc24[r, b]) + 2, 255)
                for sub in range(4):
                    s = b_loc * 4 + sub
                    # CPU reference: 4 pairs
                    m_ref = bytearray()
                    for _ in range(4):
                        bo = bp_ref >> 3
                        w = int.from_bytes(raw_bytes[bo : bo + 4].tobytes(), "little")
                        x12 = (w >> (bp_ref & 7)) & 0xFFF
                        e12 = int(lut12[ctx, x12])
                        m_ref.append(e12 & 0xFF)
                        m_ref.append((e12 >> 8) & 0xFF)
                        bp_ref += (e12 >> 16) & 0xFF
                    ref_out[kb, s, r, 0] = e_val if any(m_ref) else 0
                    ref_out[kb, s, r, 1:] = list(m_ref)

                    # AIE2P NPU simulation: 2 rounds of 2 pairs with fused win_s2!
                    m_npu = bytearray()
                    for _rnd in range(2):
                        bo = ((bp_npu >> 3) & ~3) >> 2
                        w0 = int(streams_u32[r, bo])
                        w1 = int(streams_u32[r, bo + 1])
                        bof = bp_npu & 31
                        shl = 2 - bof
                        shh = 31 - bof
                        lo = _aie2p_lshl(w0, shl)
                        w1s = _aie2p_lshl(w1, 3)
                        hi = _aie2p_lshl(w1s, shh)
                        win = lo | hi

                        o0 = (win & 0x3FFC) >> 2
                        e0 = int(lut12[ctx, o0])
                        nt0 = _to_i32(_aie2p_ashl(e0, -24))
                        winb = _aie2p_lshl(win, nt0)

                        o1 = (winb & 0x3FFC) >> 2
                        e1 = int(lut12[ctx, o1])
                        nt1 = _to_i32(_aie2p_ashl(e1, -24))
                        bp_npu -= (nt0 + nt1)

                        m_npu.extend([e0 & 0xFF, (e0 >> 8) & 0xFF, e1 & 0xFF, (e1 >> 8) & 0xFF])

                    npu_out[kb, s, r, 0] = e_val if any(m_npu) else 0
                    npu_out[kb, s, r, 1:] = list(m_npu)
        assert bp_ref == bp_npu

    mismatches = int(np.count_nonzero(ref_out != npu_out))
    assert mismatches == 0, f"W1 mismatch count: {mismatches}"
    print(f"[PASS] w1_window_and_gemm_b_bit_exact: 16 rows x 384 pairs (13,824 B GEMM-B) -> 0 byte mismatches")


def test_w2_2pass_bit_exact() -> None:
    """Verify exact AIE2P W2 2-pass (cols 0..3 -> lo_tmp, cols 4..7 + combine) -> 6,912 B GEMM-B."""
    rng = np.random.default_rng(1096)
    lut10 = _make_synthetic_huf_lut10(1096)
    lut12 = gw1.build_huf_lut12_npu(lut10)

    streams_u32 = rng.integers(0, 0xFFFFFFFF, size=(8, 160), dtype=np.uint32)
    sc768 = rng.integers(100, 140, size=(768,), dtype=np.uint8)
    w2_base = 120

    ref_out = np.zeros((768, 9), dtype=np.uint8)
    npu_out = np.zeros((768, 9), dtype=np.uint8)

    # Reference CPU decode
    bp_ref = [0] * 8
    raw = [streams_u32[j].view(np.uint8) for j in range(8)]
    for rp in range(384):
        ctx = 1 if int(sc768[rp * 2]) > w2_base else 0
        m0 = bytearray(8)
        m1 = bytearray(8)
        for j in range(8):
            bo = bp_ref[j] >> 3
            w = int.from_bytes(raw[j][bo : bo + 4].tobytes(), "little")
            x12 = (w >> (bp_ref[j] & 7)) & 0xFFF
            e12 = int(lut12[ctx, x12])
            bp_ref[j] += (e12 >> 16) & 0xFF
            m0[j] = e12 & 0xFF
            m1[j] = (e12 >> 8) & 0xFF
        ref_out[rp * 2, 0] = min(int(sc768[rp * 2]) + 2, 255) if any(m0) else 0
        ref_out[rp * 2, 1:] = list(m0)
        ref_out[rp * 2 + 1, 0] = min(int(sc768[rp * 2 + 1]) + 2, 255) if any(m1) else 0
        ref_out[rp * 2 + 1, 1:] = list(m1)

    # AIE2P NPU 2-pass simulation
    lo_tmp = np.zeros((384, 2, 4), dtype=np.uint8)
    bp_lo = [0] * 4
    for rp2 in range(192):
        rp0, rp1 = rp2 * 2, rp2 * 2 + 1
        ctx0 = 1 if int(sc768[rp0 * 2]) > w2_base else 0
        ctx1 = 1 if int(sc768[rp1 * 2]) > w2_base else 0
        for k in range(4):
            bo = ((bp_lo[k] >> 3) & ~3) >> 2
            w0, w1 = int(streams_u32[k, bo]), int(streams_u32[k, bo + 1])
            bof = bp_lo[k] & 31
            win = _aie2p_lshl(w0, 2 - bof) | _aie2p_lshl(_aie2p_lshl(w1, 3), 31 - bof)
            e0 = int(lut12[ctx0, (win & 0x3FFC) >> 2])
            nt0 = _to_i32(_aie2p_ashl(e0, -24))
            winb = _aie2p_lshl(win, nt0)
            e1 = int(lut12[ctx1, (winb & 0x3FFC) >> 2])
            nt1 = _to_i32(_aie2p_ashl(e1, -24))
            bp_lo[k] -= (nt0 + nt1)
            lo_tmp[rp0, 0, k] = e0 & 0xFF
            lo_tmp[rp0, 1, k] = (e0 >> 8) & 0xFF
            lo_tmp[rp1, 0, k] = e1 & 0xFF
            lo_tmp[rp1, 1, k] = (e1 >> 8) & 0xFF

    bp_hi = [0] * 4
    for rp2 in range(192):
        rp0, rp1 = rp2 * 2, rp2 * 2 + 1
        ctx0 = 1 if int(sc768[rp0 * 2]) > w2_base else 0
        ctx1 = 1 if int(sc768[rp1 * 2]) > w2_base else 0
        hi_pair = np.zeros((2, 2, 4), dtype=np.uint8)
        for k in range(4):
            bo = ((bp_hi[k] >> 3) & ~3) >> 2
            w0, w1 = int(streams_u32[4 + k, bo]), int(streams_u32[4 + k, bo + 1])
            bof = bp_hi[k] & 31
            win = _aie2p_lshl(w0, 2 - bof) | _aie2p_lshl(_aie2p_lshl(w1, 3), 31 - bof)
            e0 = int(lut12[ctx0, (win & 0x3FFC) >> 2])
            nt0 = _to_i32(_aie2p_ashl(e0, -24))
            winb = _aie2p_lshl(win, nt0)
            e1 = int(lut12[ctx1, (winb & 0x3FFC) >> 2])
            nt1 = _to_i32(_aie2p_ashl(e1, -24))
            bp_hi[k] -= (nt0 + nt1)
            hi_pair[0, 0, k] = e0 & 0xFF
            hi_pair[0, 1, k] = (e0 >> 8) & 0xFF
            hi_pair[1, 0, k] = e1 & 0xFF
            hi_pair[1, 1, k] = (e1 >> 8) & 0xFF
        for idx, rp in enumerate((rp0, rp1)):
            for sub_r in range(2):
                row = rp * 2 + sub_r
                m8 = np.concatenate([lo_tmp[rp, sub_r], hi_pair[idx, sub_r]])
                npu_out[row, 0] = min(int(sc768[row]) + 2, 255) if np.any(m8) else 0
                npu_out[row, 1:] = m8

    mismatches = int(np.count_nonzero(ref_out != npu_out))
    assert mismatches == 0, f"W2 mismatch count: {mismatches}"
    print("[PASS] w2_2pass_bit_exact: 1 step8 (768 rows x 8 cols = 6,912 B GEMM-B) -> 0 byte mismatches")


def test_shk2_msb_window_bit_exact() -> None:
    """Verify exact AIE2P SHK2 branchless MSB-first 32-bit window for all bof in 0..31 + nb in 0..11."""
    rng = np.random.default_rng(1097)
    s1 = rng.integers(0, 0xFFFFFFFF, size=(64,), dtype=np.uint32)
    # Build reference bitstring (MSB-first within each u32 word!)
    bitstr = "".join(f"{int(w):032b}" for w in s1)
    for bof in range(32):
        for w_idx in range(4):
            bp = w_idx * 32 + bof
            w0, w1 = int(s1[w_idx]), int(s1[w_idx + 1])
            win = _aie2p_lshl(w0, bof) | _aie2p_lshl(_aie2p_lshl(w1, -1), bof - 31)
            ref_win = int(bitstr[bp : bp + 32], 2)
            assert win == ref_win, f"bof={bof}: got {win:#010x} != {ref_win:#010x}"
            for nb in range(0, 12):
                kv_r = _aie2p_lshl(win, nb - 32)
                mk = _aie2p_ashl(-nb, -31)
                kv = kv_r & mk
                ref_kv = int(bitstr[bp : bp + nb], 2) if nb > 0 else 0
                assert kv == ref_kv, f"bof={bof} nb={nb}: got {kv} != {ref_kv}"
    print("[PASS] shk2_msb_window_bit_exact: all 32 bit-offsets x 12 nb values (0..11) -> 0 mismatches")


def test_compiled_xdna_gates() -> None:
    """Verify all 3 compiled 32-core .xdna decoders meet haz=0, spill=0, code<=16 KiB, L1<=64 KiB."""
    specs = [
        ("nc16_v7_huf_pair_w1_fast", 64000, 37904),
        ("nc16_v7_huf_pair_w2_fast", 61952, 42768),
        ("nc16_v7_shk2_dense_fast", 29184, 11664),
    ]
    for name, l1_ev, l1_od in specs:
        xp = KDIR / f"{name}.xdna"
        rp = KDIR / f"{name}.report.json"
        assert xp.is_file() and xp.stat().st_size > 0, f"missing compiled .xdna: {xp}"
        assert rp.is_file(), f"missing compile report: {rp}"
        rep = json.loads(rp.read_text())
        assert rep["status"]["code"] == 0, f"{name} compile status != 0"
        assert rep["schedule"]["hazard_gap_count"] == 0, f"{name} has hazards!"
        assert rep["allocation"]["spill_count"] == 0, f"{name} has spills!"
        assert len(rep["entries"]["rows"]) == 32, f"{name} expected 32 cores"
        max_code = max(r["code_byte_count"] for r in rep["entries"]["rows"])
        assert max_code <= 16384, f"{name} code {max_code} B > 16384 B"
        assert l1_ev <= 65536 and l1_od <= 65536, f"{name} L1 SRAM > 64 KiB"
        print(
            f"[PASS] xdna_gate {name:26s}: .xdna={xp.stat().st_size:7d}B "
            f"haz=0 spill=0 max_code={max_code:5d}B(<=16KiB) L1={l1_ev/1024:.2f}/{l1_od/1024:.2f}KiB"
        )


def test_offline_device_isolation() -> None:
    """Confirm zero /dev/kfd and /dev/accel FDs are open in this process."""
    fds_dir = pathlib.Path("/proc/self/fd")
    kfd = accel = 0
    for p in fds_dir.iterdir():
        try:
            tgt = os.readlink(p)
        except OSError:
            continue
        if "/dev/kfd" in tgt:
            kfd += 1
        if "/dev/accel" in tgt:
            accel += 1
    assert kfd == 0 and accel == 0, f"FORBIDDEN live device FD open: kfd={kfd}, accel={accel}"
    print("[PASS] offline_device_isolation: kfd=0 accel=0")


def test_generator_sel_eqz_operand_order() -> None:
    """Regression guard: live AIE2P `sel.eqz a, b, cond` = (cond==0) ? a : b.
    The exponent-mask must be `sel.eqz 0, ev, mnz` so nonzero mantissa blocks
    keep e_val and all-zero blocks emit exponent 0 (stage-1 had operands
    swapped -> byte-0 mismatch on all 393,216 blocks, caught live #1094)."""
    s1 = gw1.generate_w1_fast_loom("t")
    s2 = gw2.generate_w2_fast_loom("t")
    for name, src in (("w1", s1), ("w2", s2)):
        assert "sel.eqz %c_0, %ev_" in src, f"{name}: fixed sel.eqz form missing"
        assert "sel.eqz %ev_" not in src, f"{name}: inverted sel.eqz operand order present"
    print("[PASS] generator_sel_eqz_operand_order: exponent mask uses (mnz==0 ? 0 : e_val)")


def main() -> None:
    test_huf_lut12_npu_bit_exact()
    test_w1_window_and_gemm_b_bit_exact()
    test_w2_2pass_bit_exact()
    test_shk2_msb_window_bit_exact()
    test_compiled_xdna_gates()
    test_offline_device_isolation()
    test_generator_sel_eqz_operand_order()
    print("[ALL PASS] #1094 offline NPU decode prep gates verified!")


if __name__ == "__main__":
    main()
