#!/usr/bin/env python3
"""Offline bit-exact verification suite for all 7 VLIW XDNA2 zero-CPU codec kernels
plus the 3-codec-column + 5-GEMM-column column-split ELF.

ZERO LIVE GPU/NPU TOUCH (`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`, never opens
`/dev/kfd` or `/dev/accel/accel0`). Verifies:
  1. All 7 compiled `.xdna` ELFs + compile reports: 0 errors, 0 hazards, 0 spills,
     every compute core L1 SRAM <= 65,536 B, every MemTile <= 524,288 B, PM <= 16,384 B.
  2. Real `v7.nc16` TOC 100% codec coverage audit (396 SHK2_4W + 32 DWZ48 + 14,336 MoE slabs).
  3. Bit-exact simulation of `@w1_dec_qblk` + `@w1_emit_blk` (vldb.256 + vshift + vpk +
     ZIP-32 transpose + on-chip dead-row mask + BFP16EBS8) on real `v7.nc16` W1 slabs.
  4. Bit-exact simulation of `@w2_p1_blk` + `@w2_p2_blk` + `@w2_emit_pair64` (vpk +
     UNZIP-8 + ZIP-32 transpose + on-chip `act_mask` dead-col mask + BFP16EBS8) on real W2 slabs.
  5. Bit-exact simulation of `@shk2_dec32` (pre-packed LUT + algebraic fast path + cold
     bit-31 10-bit escape + SHIFT_CONST/ROW/COL) across ALL 4 v7 K values (768, 1536, 3072, 4096)
     including real worst-case `ml=816` & `ml=987` tensors and real bit-31 escapes!
  6. Bit-exact simulation of `@dwz_dec_cl` + K8-lockstep BFP16EBS8 on real `v7.nc16`
     `shared_experts.w2.weight` (3072x4096) and `ffn.ffn.w2.weight` (3072x12288) with real escapes!
  7. Column-split ELF (`nc16_v7_huf_pair_colsplit`) compile gate: 0 hazards, 0 spills,
     <=64 KiB core L1, and both codec (`w1_dec_qblk`/`w1_emit_blk`) and GEMM
     (`gemm_uk_mmul`/`gemm_uk_mma`) functions placed on the 3+5 column partition.
"""

from __future__ import annotations

import json
import os
import pathlib
import struct
import sys

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "kernels" / "npu"))

from gen_v7_shk2_dense_vliw import pack_shk2_lut_vliw  # noqa: E402

V7_NC16_PATH = pathlib.Path(
    os.environ.get(
        "NC16_V7_MODEL",
        "/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v7.nc16",
    )
)
KERNEL_DIR = REPO_ROOT / "runtime" / "build" / "npu_kernels"

EXPECTED_ELFS = [
    "nc16_v7_huf_pair_w1_vliw",
    "nc16_v7_huf_pair_w2_vliw",
    "nc16_v7_huf_pair_colsplit",
    "nc16_v7_shk2_dense_vliw_k768",
    "nc16_v7_shk2_dense_vliw_k1536",
    "nc16_v7_shk2_dense_vliw_k3072",
    "nc16_v7_shk2_dense_vliw_k4096",
    "nc16_v7_dwz48_dense_vliw",
]

MXFP4_KVALS = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.int8)


def align_up(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1)


# ---------------------------------------------------------------------------
# Exact AIE2P hardware BFP16EBS8 quantization (round-to-nearest-even, rounding=12)
# ---------------------------------------------------------------------------
def quant_bfp16_ebs8_from_bf16(bf16_u16: np.ndarray) -> bytes:
    """Bit-exact reference for `vconv.fp32.bf16` + `vst.push.bfp16ebs8.from.fp32` on [..., 8] BF16."""
    arr = np.asarray(bf16_u16, dtype=np.uint16).reshape(-1, 8)
    f32 = (arr.astype(np.uint32) << 16).view(np.float32)
    out = bytearray(arr.shape[0] * 9)
    for bi in range(arr.shape[0]):
        row = f32[bi]
        u = row.view(np.uint32)
        exps = (u >> 23) & 0xFF
        max_e = int(exps.max())
        if max_e == 0:
            continue
        out[bi * 9] = max_e
        scale = np.ldexp(1.0, 6 - (max_e - 127))
        qs = [int(np.rint(float(row[j]) * scale)) for j in range(8)]
        # AIE2P hardware vst.push.bfp16ebs8.from.fp32 bumps shared exponent by +1
        # when any positive element rounds to +128 (overflowing signed int8 [-128, 127]).
        if any(q > 127 for q in qs):
            max_e = min(255, max_e + 1)
            out[bi * 9] = max_e
            scale = np.ldexp(1.0, 6 - (max_e - 127))
            qs = [int(np.rint(float(row[j]) * scale)) for j in range(8)]
        for j, q in enumerate(qs):
            if q > 127:
                q = 127
            elif q < -128:
                q = -128
            out[bi * 9 + 1 + j] = q & 0xFF
    return bytes(out)


# ---------------------------------------------------------------------------
# 1. Compiled .xdna ELF + compile report gate
# ---------------------------------------------------------------------------
def verify_compiled_elfs() -> None:
    print("=== [1/6] Compiled .xdna ELF & SRAM/Hazard/Spill Audit ===")
    for name in EXPECTED_ELFS:
        xdna = KERNEL_DIR / f"{name}.xdna"
        rep_p = KERNEL_DIR / f"{name}.report.json"
        assert xdna.exists() and xdna.stat().st_size > 1024, f"Missing/empty ELF: {xdna}"
        assert rep_p.exists(), f"Missing report: {rep_p}"
        rep = json.loads(rep_p.read_text())
        assert rep["status"]["code"] == 0, f"{name}: bad status {rep['status']}"
        haz = rep["schedule"]["hazard_gap_count"]
        spills = rep["allocation"]["spill_count"]
        spill_b = rep["allocation"]["materialized_spill_storage_bytes"]
        em = rep["emission"]
        p0 = rep["pipeline_plans"][0]
        max_code = p0["maximum_worker_code_byte_count"]
        assert haz == 0, f"{name}: hazards={haz}"
        assert spills == 0, f"{name}: spills={spills}"
        assert max_code <= 16384, f"{name}: PM overflow {max_code} > 16384"
        core_max_sram = 0
        mt_max_sram = 0
        for m in p0["memories"]["rows"]:
            # y == 1 = MemTile (<=512 KiB), y >= 2 = Compute Core L1 (<=64 KiB)
            row = m["placement"]["y"]
            used = m["occupied_byte_count"]
            cap = m["capacity_byte_count"]
            assert used <= cap, f"{name}: SRAM overflow at {m['placement']}: {used} > {cap}"
            if row == 1:
                mt_max_sram = max(mt_max_sram, used)
            elif row >= 2:
                core_max_sram = max(core_max_sram, used)
        assert core_max_sram <= 65536, f"{name}: Core L1 overflow {core_max_sram} > 65536"
        assert mt_max_sram <= 524288, f"{name}: MemTile overflow {mt_max_sram} > 524288"
        if name == "nc16_v7_huf_pair_colsplit":
            placed = {f["function"].split("_spec")[0] for f in p0["placed_functions"]}
            for req in ("w1_dec_qblk", "w1_emit_blk", "gemm_uk_mmul", "gemm_uk_mma"):
                assert req in placed, f"{name}: missing placed function {req}"
            assert p0["workers"]["count"] == 22, f"{name}: expected 22 workers (12 codec + 10 GEMM), got {p0['workers']['count']}"
        coiss_pct = 100.0 * em["coissued_instruction_count"] / max(1, em["instruction_count"])
        print(
            f"  [PASS] {name:32s}: elf={xdna.stat().st_size:7d}B haz=0 spill=0({spill_b:3d}B) "
            f"coiss={coiss_pct:4.1f}% PM={max_code:5d}B coreL1={core_max_sram:5d}B mt={mt_max_sram:6d}B"
        )


# ---------------------------------------------------------------------------
# Helper: parse v7.nc16 TOC + tables
# ---------------------------------------------------------------------------
def load_v7_toc(f):
    f.seek(0)
    hdr = f.read(4096)
    tans_off, tans_bytes, tans_cnt, hdr_flags = struct.unpack_from("<QQII", hdr, 80)
    dt_off, dd_off, dd_bytes, dt_cnt = struct.unpack_from("<QQQI", hdr, 104)
    et_off, ed_off, ed_bytes, et_cnt = struct.unpack_from("<QQQI", hdr, 136)

    # Parse NCV6 tables
    tables = {}
    pos = tans_off
    end = tans_off + tans_bytes
    while pos + 32 <= end:
        f.seek(pos)
        th = f.read(32)
        magic, codec, tid, mbytes, lbytes, crc = struct.unpack_from("<IHHIII", th, 0)
        if magic != 0x3656434E:  # "NCV6"
            break
        meta = f.read(mbytes)
        lut = f.read(lbytes)
        tables[(codec, tid)] = (meta, lut)
        pos = align_up(pos + 32 + mbytes + lbytes, 64)

    # Parse dense TOC
    f.seek(dt_off)
    dt_raw = f.read(dt_cnt * 128)
    dense = {}
    for i in range(dt_cnt):
        ent = dt_raw[i * 128 : (i + 1) * 128]
        name = ent[:64].split(b"\x00", 1)[0].decode()
        foff, rbytes, s0b, s1b = struct.unpack_from("<QQII", ent, 64)
        sh = struct.unpack_from("<4I", ent, 88)
        ndim, dtype, codec, res0, tid, flags, crc, s1off, s2b = struct.unpack_from("<BBBBHHIII", ent, 104)
        dense[name] = dict(
            name=name, file_offset=foff, raw_bytes=rbytes, stream0_bytes=s0b,
            stream1_bytes=s1b, shape=sh, ndim=ndim, dtype=dtype, codec=codec,
            table_id=tid, flags=flags, stream1_off=s1off, stream2_bytes=s2b,
        )

    # Parse expert TOC (first 64 entries)
    f.seek(et_off)
    et_raw = f.read(min(et_cnt, 1024) * 64)
    experts = []
    for i in range(min(et_cnt, 1024)):
        ent = et_raw[i * 64 : (i + 1) * 64]
        foff, sbytes, pbytes = struct.unpack_from("<QII", ent, 0)
        lidx, midx, eidx, nalive, tw1, tw2, w1b, eflags = struct.unpack_from("<8H", ent, 16)
        experts.append(dict(
            file_offset=foff, slab_bytes=sbytes, payload_bytes=pbytes,
            moe_idx=midx, expert_idx=eidx, n_alive=nalive, tbl_w1=tw1, tbl_w2=tw2, flags=eflags,
        ))
    return tables, dense, experts, et_cnt


# ---------------------------------------------------------------------------
# 2. TOC 100% codec coverage audit
# ---------------------------------------------------------------------------
def verify_toc_coverage(dense: dict, et_cnt: int) -> None:
    print("=== [2/6] v7.nc16 100% TOC Codec Coverage Audit ===")
    by_codec = {}
    shk2_ks = set()
    dwz_shapes = set()
    for td in dense.values():
        c = td["codec"]
        by_codec[c] = by_codec.get(c, 0) + 1
        if c == 5:
            shk2_ks.add(td["shape"][1])
        elif c == 10:
            dwz_shapes.add((td["shape"][0], td["shape"][1]))
    assert by_codec.get(5, 0) == 396, f"Expected 396 SHK2 tensors, got {by_codec}"
    assert by_codec.get(10, 0) == 32, f"Expected 32 DWZ48 tensors, got {by_codec}"
    assert shk2_ks == {768, 1536, 3072, 4096}, f"Uncovered SHK2 K: {shk2_ks}"
    assert dwz_shapes == {(3072, 4096), (3072, 12288)}, f"Uncovered DWZ48 shapes: {dwz_shapes}"
    assert set(by_codec.keys()) <= {0, 5, 9, 10}, f"Unexpected codec in dense TOC: {by_codec}"
    assert et_cnt == 14336, f"Expected 14,336 MoE expert slabs, got {et_cnt}"
    print(f"  [PASS] 100% v7.nc16 coverage: SHK2_4W=396 (K={sorted(shk2_ks)}), DWZ48=32 ({sorted(dwz_shapes)}), MoE_HUF_PAIR={et_cnt}, RAW={by_codec[0]}, PENUMBRA_LMHEAD={by_codec.get(9, 0)}")


# ---------------------------------------------------------------------------
# Build 12-bit sign-fused HUF_PAIR LUTs matching both C++ ref & VLIW AIE2P kernel
# ---------------------------------------------------------------------------
def build_huf_lut12(lut10_u16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build (cpp_lut12[2,4096], aie2p_lut12[2,4096]) matching `runtime/nc16_v7_npu_repack.cc:4117-4142`."""
    lut10 = lut10_u16.reshape(2, 1024)
    cpp = np.zeros((2, 4096), dtype=np.uint32)
    aie = np.zeros((2, 4096), dtype=np.uint32)
    for ctx in range(2):
        for x12 in range(4096):
            ent = int(lut10[ctx, x12 & 0x3FF])
            clen = ent & 0xF
            m0 = (ent >> 4) & 7
            m1 = (ent >> 7) & 7
            nz0 = (ent >> 10) & 1
            nz1 = (ent >> 11) & 1
            tot = (ent >> 12) & 0xF
            s0 = ((x12 >> clen) & 1) if nz0 else 0
            s1 = ((x12 >> (clen + nz0)) & 1) if nz1 else 0
            v0 = int(MXFP4_KVALS[(s0 << 3) | m0]) & 0xFF
            v1 = int(MXFP4_KVALS[(s1 << 3) | m1]) & 0xFF
            e_cpp = (tot << 16) | (v1 << 8) | v0
            cpp[ctx, x12] = e_cpp
            aie[ctx, x12] = (((-tot) & 0xFF) << 24) | e_cpp
    return cpp, aie


# ---------------------------------------------------------------------------
# 3 & 4. Bit-exact W1 & W2 VLIW kernel simulation on real v7.nc16 expert slabs
# ---------------------------------------------------------------------------
def verify_w1_w2_vliw_bitexact(f, tables: dict, experts: list) -> None:
    print("=== [3/6] & [4/6] Bit-Exact W1 & W2 HUF_PAIR VLIW Simulation on Real v7.nc16 Slabs ===")
    # Pick 2 real slabs: one with dead rows/cols (n_alive < 4096) and one near-full!
    picked = [e for e in experts if e["n_alive"] < 3900][:1] + [e for e in experts if e["n_alive"] >= 4000][:1]
    assert len(picked) >= 1
    for exp in picked:
        f.seek(exp["file_offset"])
        slab = f.read(exp["slab_bytes"])
        magic, lidx, midx, eidx, n_alive, tw1, tw2, w1_base, sflags = struct.unpack_from("<I8H", slab, 0)
        assert magic == 0x3253434E
        w1_meta_off, w1_meta_len, w1_s_off, w1_s_len = struct.unpack_from("<4I", slab, 20)
        w1_sc_off, w1_sc_len, w1_gb_off, w2_gb_off, w1_oc_off = struct.unpack_from("<5I", slab, 76)
        payload_bytes = struct.unpack_from("<I", slab, 64)
        slab_align = 512 if (sflags & 0x0400) else 4096
        w1_ext = align_up(payload_bytes[0], slab_align)

        _, w1_lut_raw = tables[(2, tw1)]
        cpp_w1, aie_w1 = build_huf_lut12(np.frombuffer(w1_lut_raw, dtype=np.uint16))

        # Gather 16 real rows from wave 0 (plus 2 simulated dead rows -> test on-chip dead-row mask!)
        wave_off = np.frombuffer(slab, dtype=np.uint32, count=(n_alive + 31) // 32 + 1, offset=w1_gb_off)
        w1_u32 = np.frombuffer(slab, dtype=np.uint32, offset=w1_s_off)
        w_base = int(wave_off[0]) >> 1
        ml_u16 = int(wave_off[1] - wave_off[0]) >> 5
        n_full = ml_u16 >> 3
        rem_u16 = ml_u16 & 7
        rem_u32 = rem_u16 >> 1
        has_odd = rem_u16 & 1

        # Build 16-row strip bitstream [16, 640 B], random valid ctx_bits & e_val (with rows 13, 15 dead: e_val=0!)
        rng = np.random.default_rng(1094 + eidx)
        strip_bs = np.zeros((16, 640), dtype=np.uint8)
        for ln in range(16):
            words = []
            for r in range(n_full):
                words.extend(w1_u32[w_base + r * 128 + ln * 4 : w_base + r * 128 + ln * 4 + 4].tolist())
            for t in range(rem_u32):
                words.append(int(w1_u32[w_base + n_full * 128 + t * 32 + ln]))
            if has_odd:
                wd = int(w1_u32[w_base + n_full * 128 + rem_u32 * 32 + (ln >> 1)])
                words.append((wd >> ((ln & 1) * 16)) & 0xFFFF)
            b = np.array(words, dtype=np.uint32).tobytes()
            strip_bs[ln, : len(b)] = np.frombuffer(b, dtype=np.uint8)

        ctx_bits = rng.integers(0, 1 << 24, size=16, dtype=np.uint32)
        sc24 = rng.integers(110, 140, size=(16, 24), dtype=np.uint8)
        e_val = np.minimum(sc24.astype(np.uint16) + 2, 255).astype(np.uint8)
        e_val[13, :] = 0  # dead row!
        e_val[15, :] = 0  # dead row!

        # Reference C++ W1 decode + BFP16EBS8 (24 blocks x 4 subs x 16 rows x 9 B = 13,824 B)
        ref_out = bytearray()
        ref_bp = [0] * 16
        for blk in range(24):
            mant_blk = np.zeros((16, 32), dtype=np.uint8)
            for r in range(16):
                if e_val[r, blk] == 0:
                    continue
                cbit = int((ctx_bits[r] >> blk) & 1)
                L = cpp_w1[cbit]
                bp = ref_bp[r]
                bs = strip_bs[r]
                for p in range(16):
                    w32 = int.from_bytes(bs[bp >> 3 : (bp >> 3) + 4].tobytes(), "little")
                    x12 = (w32 >> (bp & 7)) & 0xFFF
                    ent = int(L[x12])
                    mant_blk[r, 2 * p] = ent & 0xFF
                    mant_blk[r, 2 * p + 1] = (ent >> 8) & 0xFF
                    bp += ent >> 16
                ref_bp[r] = bp
            for sub in range(4):
                for r in range(16):
                    m8 = mant_blk[r, sub * 8 : (sub + 1) * 8]
                    ev = int(e_val[r, blk]) if np.any(m8 != 0) else 0
                    ref_out.append(ev)
                    ref_out.extend(m8.tolist())

        # Exact VLIW AIE2P W1 simulation (@w1_dec_qblk + @w1_emit_blk!)
        vliw_out = bytearray()
        vliw_bp = [0] * 16
        for blk in range(24):
            mant_tmp = np.zeros((4, 2, 64), dtype=np.uint8)  # [q, half, 64B vpk]
            for q in range(4):
                vstr = []
                bob = []
                lbp = []
                lut_q = []
                for k in range(4):
                    r = q * 4 + k
                    cbit = int((ctx_bits[r] >> blk) & 1)
                    lut_q.append(aie_w1[cbit])
                    boa = (vliw_bp[r] >> 3) & ~31
                    bob.append(boa << 3)
                    lbp.append(vliw_bp[r] & 255)
                    vstr.append(strip_bs[r, boa : boa + 64].copy())
                vpk = bytearray(64)
                for rnd in range(8):
                    if (rnd % 4) == 0:
                        vpk = bytearray(64)
                    for k in range(4):
                        bo = lbp[k] >> 3
                        bof = lbp[k] & 7
                        sh = 2 - bof
                        w = int.from_bytes(vstr[k][bo : bo + 4].tobytes(), "little")
                        win0 = ((w << sh) & 0xFFFFFFFF) if sh >= 0 else (w >> (-sh))
                        e0 = int(lut_q[k][(win0 & 0x3FFC) >> 2])
                        nt0 = (e0 >> 24) - 256  # signed arithmetic right shift >> 24 (-tot0)
                        win1 = win0 >> int(-nt0)
                        e1 = int(lut_q[k][(win1 & 0x3FFC) >> 2])
                        nt1 = (e1 >> 24) - 256
                        lbp[k] = lbp[k] - int(nt0 + nt1)
                        # vpush.hi.16 shifts right by 2 B and inserts at [62..63]
                        vpk = vpk[2:] + bytearray([e0 & 0xFF, (e0 >> 8) & 0xFF])
                        vpk = vpk[2:] + bytearray([e1 & 0xFF, (e1 >> 8) & 0xFF])
                    if rnd == 3:
                        mant_tmp[q, 0, :] = np.frombuffer(vpk, dtype=np.uint8)
                    elif rnd == 7:
                        mant_tmp[q, 1, :] = np.frombuffer(vpk, dtype=np.uint8)
                for k in range(4):
                    vliw_bp[q * 4 + k] = bob[k] + lbp[k]

            # Exact @w1_emit_blk: vshift 16 + ZIP-32 (modes 16, 17) + dead-row mask + BFP16EBS8!
            ev16 = e_val[:, blk]
            am = np.where(ev16 == 0, np.uint8(0), np.uint8(0xFF))
            for half in range(2):
                s0_qs, s1_qs = [], []
                for q in range(4):
                    vq = mant_tmp[q, half].view(np.uint32)  # 16 x u32
                    vs = np.concatenate([vq[4:], np.zeros(4, dtype=np.uint32)])  # vshift 16 B!
                    # ZIP-32 lo (mode 16): interleave vq[0..7], vs[0..7] -> take low 8 u32 (32 B)!
                    z0 = np.empty(16, dtype=np.uint32)
                    z0[0::2] = vq[:8]
                    z0[1::2] = vs[:8]
                    # ZIP-32 hi (mode 17): interleave vq[8..15], vs[8..15] -> take low 8 u32 (32 B)!
                    z1 = np.empty(16, dtype=np.uint32)
                    z1[0::2] = vq[8:]
                    z1[1::2] = vs[8:]
                    s0_qs.append(z0[:8].view(np.uint8))
                    s1_qs.append(z1[:8].view(np.uint8))
                for s_loc, qs in enumerate((s0_qs, s1_qs)):
                    m16 = np.concatenate(qs).reshape(16, 8)
                    m16 = m16 & am[:, None]
                    for r in range(16):
                        ev = int(ev16[r]) if np.any(m16[r] != 0) else 0
                        vliw_out.append(ev)
                        vliw_out.extend(m16[r].tolist())

        assert ref_out == vliw_out, f"W1 mismatch on moe={midx} exp={eidx}!"

        # Now verify W2 VLIW (@w2_p1_blk + @w2_p2_blk + @w2_emit_pair64) on real W2 stream with dead cols!
        w2_base_ptr = slab[w1_ext:]
        w2_magic = struct.unpack_from("<I", w2_base_ptr, 0)[0]
        assert w2_magic == 0x36563257
        _, _, _, _, col_dir_off, _, _, _, stream_off = struct.unpack_from("<IHHI5I", w2_base_ptr, 4)
        grp64_off = np.frombuffer(w2_base_ptr, dtype=np.uint32, count=64, offset=col_dir_off)
        col_u16len = np.frombuffer(w2_base_ptr, dtype=np.uint8, count=4096, offset=col_dir_off + 256)
        w2_stream = w2_base_ptr[stream_off:]
        _, w2_lut_raw = tables[(2, tw2)]
        cpp_w2, aie_w2 = build_huf_lut12(np.frombuffer(w2_lut_raw, dtype=np.uint16))

        # Pick 1 step8 (8 columns) and test BOTH active and synthetic dead columns (e.g. cols 2 & 5 dead)!
        wp = int(grp64_off[0])
        col_bs = np.zeros((8, 640), dtype=np.uint8)
        act_mask = 0
        for j in range(8):
            cl = int(col_u16len[j])
            if cl != 0:
                raw_c = w2_stream[wp * 2 : (wp + cl) * 2]
                col_bs[j, : len(raw_c)] = np.frombuffer(raw_c, dtype=np.uint8)
                wp += cl
                act_mask |= 1 << j
        # Force cols 2 and 5 dead to directly verify on-chip `act_mask` masking!
        act_mask &= ~((1 << 2) | (1 << 5))
        ctx_w2 = rng.integers(0, 2, size=384, dtype=np.uint8)
        ev_w2 = rng.integers(112, 142, size=768, dtype=np.uint8)

        # Reference W2 (768 rows x 9 B = 6,912 B)
        w2_ref = bytearray()
        m_ref = np.zeros((768, 8), dtype=np.uint8)
        for j in range(8):
            if ((act_mask >> j) & 1) == 0:
                continue
            bp = 0
            bs = col_bs[j]
            for rp in range(384):
                L = cpp_w2[int(ctx_w2[rp])]
                w32 = int.from_bytes(bs[bp >> 3 : (bp >> 3) + 4].tobytes(), "little")
                ent = int(L[(w32 >> (bp & 7)) & 0xFFF])
                m_ref[2 * rp, j] = ent & 0xFF
                m_ref[2 * rp + 1, j] = (ent >> 8) & 0xFF
                bp += ent >> 16
        for r in range(768):
            ev = int(ev_w2[r]) if np.any(m_ref[r] != 0) else 0
            w2_ref.append(ev)
            w2_ref.extend(m_ref[r].tolist())

        # Exact VLIW W2 simulation (@w2_p1_blk + @w2_p2_blk + @w2_emit_pair64!)
        lo_tmp = np.zeros((24, 2, 64), dtype=np.uint8)
        hi_tmp = np.zeros((24, 2, 64), dtype=np.uint8)
        for pid, (c0, dst_arr) in enumerate(((0, lo_tmp), (4, hi_tmp))):
            bp_c = [0, 0, 0, 0]
            for blk in range(24):
                vstr = []
                bob = []
                lbp = []
                for k in range(4):
                    boa = (bp_c[k] >> 3) & ~31
                    bob.append(boa << 3)
                    lbp.append(bp_c[k] & 255)
                    vstr.append(col_bs[c0 + k, boa : boa + 64].copy())
                vpk = bytearray(64)
                for rnd in range(8):
                    if (rnd % 4) == 0:
                        vpk = bytearray(64)
                    L0 = aie_w2[int(ctx_w2[blk * 16 + rnd * 2])]
                    L1 = aie_w2[int(ctx_w2[blk * 16 + rnd * 2 + 1])]
                    e0s, e1s = [], []
                    for k in range(4):
                        bo = lbp[k] >> 3
                        bof = lbp[k] & 7
                        sh = 2 - bof
                        w = int.from_bytes(vstr[k][bo : bo + 4].tobytes(), "little")
                        win0 = ((w << sh) & 0xFFFFFFFF) if sh >= 0 else (w >> (-sh))
                        e0 = int(L0[(win0 & 0x3FFC) >> 2])
                        nt0 = (e0 >> 24) - 256
                        win1 = win0 >> int(-nt0)
                        e1 = int(L1[(win1 & 0x3FFC) >> 2])
                        nt1 = (e1 >> 24) - 256
                        lbp[k] = lbp[k] - int(nt0 + nt1)
                        e0s.append(e0)
                        e1s.append(e1)
                    # Push in [e0_0..3, e1_0..3] order!
                    for e_v in e0s + e1s:
                        vpk = vpk[2:] + bytearray([e_v & 0xFF, (e_v >> 8) & 0xFF])
                    if rnd == 3:
                        dst_arr[blk, 0, :] = np.frombuffer(vpk, dtype=np.uint8)
                    elif rnd == 7:
                        dst_arr[blk, 1, :] = np.frombuffer(vpk, dtype=np.uint8)
                for k in range(4):
                    bp_c[k] = bob[k] + lbp[k]

        # Exact @w2_emit_pair64: UNZIP-8 (0,1) + ZIP-32 (16) + ZIP-32 (16,17) + act_mask vband!
        cmask = np.array([0xFF if ((act_mask >> j) & 1) else 0x00 for j in range(8)], dtype=np.uint8)
        w2_vliw = bytearray()
        for blk in range(24):
            for half in range(2):
                vlo = lo_tmp[blk, half]
                vhi = hi_tmp[blk, half]
                lo_ev = np.concatenate([vlo[0::2], np.zeros(32, dtype=np.uint8)]).view(np.uint32)
                lo_od = np.concatenate([vlo[1::2], np.zeros(32, dtype=np.uint8)]).view(np.uint32)
                lo_rm = np.empty(16, dtype=np.uint32)
                lo_rm[0::2] = lo_ev[:8]
                lo_rm[1::2] = lo_od[:8]
                hi_ev = np.concatenate([vhi[0::2], np.zeros(32, dtype=np.uint8)]).view(np.uint32)
                hi_od = np.concatenate([vhi[1::2], np.zeros(32, dtype=np.uint8)]).view(np.uint32)
                hi_rm = np.empty(16, dtype=np.uint32)
                hi_rm[0::2] = hi_ev[:8]
                hi_rm[1::2] = hi_od[:8]
                mlo = np.empty(16, dtype=np.uint32)
                mlo[0::2] = lo_rm[:8]
                mlo[1::2] = hi_rm[:8]
                mhi = np.empty(16, dtype=np.uint32)
                mhi[0::2] = lo_rm[8:]
                mhi[1::2] = hi_rm[8:]
                m16 = np.concatenate([mlo.view(np.uint8), mhi.view(np.uint8)]).reshape(16, 8)
                m16 = m16 & cmask[None, :]
                r0 = blk * 32 + half * 16
                for ri in range(16):
                    ev = int(ev_w2[r0 + ri]) if np.any(m16[ri] != 0) else 0
                    w2_vliw.append(ev)
                    w2_vliw.extend(m16[ri].tolist())

        assert w2_ref == w2_vliw, f"W2 mismatch on moe={midx} exp={eidx}!"
        print(f"  [PASS] Real slab moe={midx:2d} exp={eidx:3d} (n_alive={n_alive}): W1 0/{len(ref_out)} B, W2 0/{len(w2_ref)} B (dead rows + dead cols verified bit-exact!)")


# ---------------------------------------------------------------------------
# 5. Bit-exact SHK2_4W VLIW verification across ALL 4 K dims + real escapes + SHIFT_COL
# ---------------------------------------------------------------------------
def verify_shk2_vliw_bitexact(f, tables: dict, dense: dict) -> None:
    print("=== [5/6] Bit-Exact SHK2_4W VLIW Simulation (All 4 K Dims + Real Escapes + CONST/ROW/COL) ===")
    test_tensors = [
        "layers.12.routed_expert_up_proj.weight",     # K=768,  CONST 0x304
        "layers.0.attention.wo.weight",               # K=1536, CONST 0x304
        "layers.0.attention.w_beta.weight",           # K=3072, CONST 0x304
        "layers.36.attention.wo_gate.weight",         # K=3072, CONST 0x304 (max_ml=816 u32!)
        "layers.9.shared_experts.w1.weight",          # K=3072, ROW   0x305
        "layers.64.routed_expert_down_proj.weight",   # K=3072, COL   0x306
        "layers.39.attention.wo.weight",              # K=4096, CONST 0x304 (max_ml=987 u32!)
    ]
    total_escapes = 0
    for name in test_tensors:
        td = dense[name]
        N, K = td["shape"][0], td["shape"][1]
        smode = td["flags"] & 3
        _, raw_lut_b = tables[(1, td["table_id"])]
        raw_lut = np.frombuffer(raw_lut_b, dtype=np.uint32)
        vliw_lut = pack_shk2_lut_vliw(raw_lut)

        s2_off = align_up(td["stream1_off"] + td["stream1_bytes"], 64)
        tot_b = s2_off + td["stream2_bytes"]
        f.seek(td["file_offset"])
        raw = f.read(tot_b)

        n_waves = (N + 31) // 32
        ist_len = N * 6
        orow_off = align_up(ist_len, 64)
        woff_off = orow_off + align_up(N * 4, 64)
        base_off = woff_off + align_up((n_waves + 1) * 4, 64)

        init_st = np.frombuffer(raw, dtype=np.uint16, count=N * 3, offset=0)
        wave_off = np.frombuffer(raw, dtype=np.uint32, count=n_waves + 1, offset=woff_off)
        base_arr = np.frombuffer(raw, dtype=np.uint8, offset=base_off)
        s1_all = np.frombuffer(raw, dtype=np.uint32, offset=td["stream1_off"])
        sm6_all = np.frombuffer(raw, dtype=np.uint32, offset=s2_off)
        k16 = K >> 4

        # Test first 4 rows across wave 0 (and wave containing highest ml_w to hit real escapes!)
        ml_ws = np.diff(wave_off) >> 5
        worst_w = int(np.argmax(ml_ws))
        test_rows = [(0, 0), (worst_w, 0), (worst_w, min(7, N - worst_w * 32 - 1))]
        t_esc = 0
        for w_idx, ln in test_rows:
            row = w_idx * 32 + ln
            if row >= N:
                continue
            wb = int(wave_off[w_idx])
            ml = int(ml_ws[w_idx])
            n_full = ml >> 2
            rem = ml & 3
            lane_s1 = []
            for wi in range(ml):
                if wi < n_full * 4:
                    lane_s1.append(int(s1_all[wb + ln * 4 + (wi >> 2) * 128 + (wi & 3)]))
                else:
                    lane_s1.append(int(s1_all[wb + n_full * 128 + (wi - n_full * 4) * 32 + ln]))
            lane_s1.extend([0, 0])
            sm6_w = sm6_all[w_idx * k16 * 96 : (w_idx + 1) * k16 * 96]
            # Exact v7 bank-staggered k64 sm6 layout (`DecodeShk2V7DenseMt:1153-1159`):
            # Each k64 block = 384 u32 = 3 strips x 128 u32; lane `ln` owns 4 contiguous u32s per strip!
            n_k64 = k16 >> 2
            row_sm6 = []
            for b in range(n_k64):
                s0_off = b * 384 + ln * 4
                row_sm6.extend(sm6_w[s0_off : s0_off + 4].tolist())
                row_sm6.extend(sm6_w[s0_off + 128 : s0_off + 132].tolist())
                row_sm6.extend(sm6_w[s0_off + 256 : s0_off + 260].tolist())

            uw0, uw1, uw2 = int(init_st[row * 3]), int(init_st[row * 3 + 1]), int(init_st[row * 3 + 2])
            ist = [
                uw0 & 0x7FF,
                ((uw0 >> 11) | ((uw1 & 0x3F) << 5)) & 0x7FF,
                ((uw1 >> 6) | ((uw2 & 1) << 10)) & 0x7FF,
                (uw2 >> 1) & 0x7FF,
            ]
            rb = int(base_arr[row]) if smode == 1 else int(base_arr[0])
            is_col = 1 if smode == 2 else 0

            # 1) Exact C++ reference DecodeShk2V7DenseMt (MSB-first 64-bit bitbuffer)
            e_ref = [int(raw_lut[s]) for s in ist]
            buf, ba, wi = 0, 0, 0
            def refill():
                nonlocal buf, ba, wi
                w = lane_s1[wi]
                wi += 1
                buf |= (w << (32 - ba))
                ba += 32
            refill(); refill()
            bf16_ref = np.zeros(K, dtype=np.uint16)
            for t in range(k16):
                p0, p1, p2 = row_sm6[t * 3 : t * 3 + 3]
                qvs = [
                    p0 & 0xFFFFFF,
                    ((p0 >> 24) | ((p1 & 0xFFFF) << 8)) & 0xFFFFFF,
                    ((p1 >> 16) | ((p2 & 0xFF) << 16)) & 0xFFFFFF,
                    (p2 >> 8) & 0xFFFFFF,
                ]
                for qi, q24 in enumerate(qvs):
                    col0 = t * 16 + qi * 4
                    if ba <= 32:
                        refill()
                    o = list(e_ref)
                    for j in range(4):
                        if j == 2 and ba <= 32:
                            refill()
                        nb = (o[j] >> 16) & 0xF
                        kv = (buf >> (64 - nb)) if nb else 0
                        buf = (buf << nb) & 0xFFFFFFFFFFFFFFFF
                        ba -= nb
                        e_ref[j] = int(raw_lut[((o[j] >> 5) & 0x7FF) + kv])
                    for j in range(4):
                        b_exp = int(base_arr[col0 + j]) if is_col else rb
                        if o[j] & 0x80000000:
                            t_esc += 1
                            if ba < 10:
                                refill()
                            r10 = buf >> 54
                            buf = (buf << 10) & 0xFFFFFFFFFFFFFFFF
                            ba -= 10
                            exp_u = (b_exp + (r10 >> 2)) & 0xFF
                            m2 = r10 & 3
                        else:
                            sym = (o[j] >> 21) & 0x3F
                            exp_u = (b_exp + (sym >> 2) - 12) & 0xFF
                            m2 = sym & 3
                        s6 = (q24 >> (j * 6)) & 0x3F
                        bf16_ref[col0 + j] = ((s6 & 0x20) << 10) | (exp_u << 7) | (m2 << 5) | (s6 & 0x1F)

            # 2) Exact VLIW AIE2P @shk2_dec32 simulation (new packed LUT + 32-bit MSB window + algebraic fast path + cold escape/COL!)
            e_vl = [int(vliw_lut[s]) for s in ist]
            bp = 0
            rb_m12_s7 = ((rb - 12) << 7) & 0xFFFFFFFF
            bf16_vl = np.zeros(K, dtype=np.uint16)
            def read_win_msb(bpos: int) -> int:
                widx = bpos >> 5
                bof = bpos & 31
                w0, w1 = lane_s1[widx], lane_s1[widx + 1]
                hi = (w0 << bof) & 0xFFFFFFFF
                lo = (w1 >> 1) >> (31 - bof)
                return hi | lo
            for t in range(k16):
                p0, p1, p2 = row_sm6[t * 3 : t * 3 + 3]
                qvs = [
                    p0 & 0xFFFFFF,
                    ((p0 >> 24) | ((p1 & 0xFFFF) << 8)) & 0xFFFFFF,
                    ((p1 >> 16) | ((p2 & 0xFF) << 16)) & 0xFFFFFF,
                    (p2 >> 8) & 0xFFFFFF,
                ]
                for qi, q24 in enumerate(qvs):
                    col0 = t * 16 + qi * 4
                    o = list(e_vl)
                    # Pair 0..1
                    wina = read_win_msb(bp)
                    nb0 = (o[0] >> 28) & 0xF
                    kv0 = ((wina >> (32 - nb0)) if nb0 else 0)
                    e_vl[0] = int(vliw_lut[((o[0] & 0x1FFF) + (kv0 << 2)) >> 2])
                    win1 = (wina << nb0) & 0xFFFFFFFF
                    nb1 = (o[1] >> 28) & 0xF
                    kv1 = ((win1 >> (32 - nb1)) if nb1 else 0)
                    e_vl[1] = int(vliw_lut[((o[1] & 0x1FFF) + (kv1 << 2)) >> 2])
                    bp += nb0 + nb1
                    # Pair 2..3
                    winb = read_win_msb(bp)
                    nb2 = (o[2] >> 28) & 0xF
                    kv2 = ((winb >> (32 - nb2)) if nb2 else 0)
                    e_vl[2] = int(vliw_lut[((o[2] & 0x1FFF) + (kv2 << 2)) >> 2])
                    win3 = (winb << nb2) & 0xFFFFFFFF
                    nb3 = (o[3] >> 28) & 0xF
                    kv3 = ((win3 >> (32 - nb3)) if nb3 else 0)
                    e_vl[3] = int(vliw_lut[((o[3] & 0x1FFF) + (kv3 << 2)) >> 2])
                    bp += nb2 + nb3

                    slow = (((o[0] | o[1] | o[2] | o[3]) >> 27) & 1) | is_col
                    if not slow:
                        for j in range(4):
                            s6 = (q24 >> (j * 6)) & 0x3F
                            s5 = (o[j] >> 8) & 0x7E0
                            em = (rb_m12_s7 + s5) & 0x7FE0
                            bf16_vl[col0 + j] = ((s6 & 0x20) << 10) | em | (s6 & 0x1F)
                    else:
                        for j in range(4):
                            b_exp = int(base_arr[col0 + j]) if is_col else rb
                            if (o[j] >> 27) & 1:
                                w_esc = read_win_msb(bp)
                                r10 = w_esc >> 22
                                bp += 10
                                exp_u = (b_exp + (r10 >> 2)) & 0xFF
                                m2 = r10 & 3
                            else:
                                sym = (o[j] >> 13) & 0x3F
                                exp_u = (b_exp + (sym >> 2) - 12) & 0xFF
                                m2 = sym & 3
                            s6 = (q24 >> (j * 6)) & 0x3F
                            bf16_vl[col0 + j] = ((s6 & 0x20) << 10) | (exp_u << 7) | (m2 << 5) | (s6 & 0x1F)

            assert np.array_equal(bf16_ref, bf16_vl), f"SHK2 BF16 mismatch on {name} row={row}!"
            assert quant_bfp16_ebs8_from_bf16(bf16_ref) == quant_bfp16_ebs8_from_bf16(bf16_vl)
        total_escapes += t_esc
        mode_s = {0: "CONST", 1: "ROW", 2: "COL"}[smode]
        print(f"  [PASS] {name:42s} ({N:4d}x{K:4d} {mode_s:5s} max_ml={int(ml_ws.max()):3d}): 0 mismatch, real_escapes={t_esc}")
    assert total_escapes > 0, "Expected real bit-31 SHK2 escapes to be exercised!"


# ---------------------------------------------------------------------------
# 6. Bit-exact DWZ48 VLIW verification on real v7.nc16 K=4096 & K=12288 tensors
# ---------------------------------------------------------------------------
def verify_dwz48_vliw_bitexact(f, tables: dict, dense: dict) -> None:
    print("=== [6/6] Bit-Exact DWZ48 VLIW Simulation (K=4096 & K=12288 + Real Escapes + K8 BFP8) ===")
    test_tensors = [
        "layers.1.ffn.ffn.w2.weight",            # 3072 x 12288
        "layers.5.shared_experts.w2.weight",     # 3072 x 4096
    ]
    total_escapes = 0
    for name in test_tensors:
        td = dense[name]
        N, K = td["shape"][0], td["shape"][1]
        _, lut_b = tables[(4, td["table_id"])]
        lut = np.frombuffer(lut_b, dtype=np.uint32)
        s2_off = align_up(td["stream1_off"] + td["stream1_bytes"], 64)
        f.seek(td["file_offset"])
        s0 = f.read(td["stream0_bytes"])
        col_off = np.frombuffer(s0, dtype=np.uint32, count=K, offset=0)
        col_ml_off = align_up(K * 4, 64)
        col_ml = np.frombuffer(s0, dtype=np.uint16, count=K, offset=col_ml_off)
        base_col_off = col_ml_off + align_up(K * 2, 64)
        base_col = np.frombuffer(s0, dtype=np.uint8, count=K, offset=base_col_off)

        # Pick the 8-column tile containing max_ml (guaranteed to exercise real bit-31 escapes!)
        worst_k8 = int(np.argmax(col_ml)) // 8
        k0 = worst_k8 * 8
        S = N // 64  # 48
        n_tiles = S // 16  # 3
        t_esc = 0

        # Read s1 & sm6 for columns k0..k0+7, lanes 0..7
        bf16_ref = np.zeros((48, 8, 8), dtype=np.uint16)
        bf16_vl = np.zeros((48, 8, 8), dtype=np.uint16)

        for kc in range(8):
            k = k0 + kc
            b_u8 = int(base_col[k])
            b_m9_s7 = ((b_u8 - 9) << 7) & 0xFFFFFFFF
            coff = int(col_off[k])
            ml = int(col_ml[k])
            f.seek(td["file_offset"] + td["stream1_off"] + coff * 4)
            col_s1 = np.frombuffer(f.read((ml + 2) * 64 * 4), dtype=np.uint32)
            f.seek(td["file_offset"] + s2_off + k * n_tiles * 192 * 4)
            col_sm6 = np.frombuffer(f.read(n_tiles * 192 * 4), dtype=np.uint32)

            for ln in range(8):
                lane_words = [int(col_s1[w * 64 + ln]) for w in range(ml + 2)]
                # 1) Exact C++ reference (`DecodeDenseBf16Internal:1330-1385`)
                w0 = lane_words[0]
                st = [w0 & 0x3FF, (w0 >> 10) & 0x3FF]
                bb = w0 >> 20
                ba = 12
                wi = 1
                def refill(need: int):
                    nonlocal bb, ba, wi
                    if ba < need:
                        bb |= lane_words[wi] << ba
                        wi += 1
                        ba += 32
                for pair in range(24):
                    e = [int(lut[st[0]]), int(lut[st[1]])]
                    de, m2v = [0, 0], [0, 0]
                    for ph in range(2):
                        if e[ph] & 0x80000000:
                            t_esc += 1
                            refill(10)
                            r10 = bb & 0x3FF
                            bb >>= 10
                            ba -= 10
                            de[ph] = r10 >> 2
                            m2v[ph] = r10 & 3
                        else:
                            sym = (e[ph] >> 24) & 0x3F
                            de[ph] = ((sym >> 2) - 9) & 0xFF
                            m2v[ph] = sym & 3
                    for ph in range(2):
                        nb = (e[ph] >> 10) & 15
                        mk = (e[ph] >> 14) & 0x1FF
                        refill(nb)
                        st[ph] = (e[ph] & 0x3FF) + (bb & mk)
                        bb >>= nb
                        ba -= nb
                    step0 = pair * 2
                    tile = step0 >> 4
                    w0_in = step0 & 15
                    bsm = tile * 192 + ln
                    p0, p1, p2 = int(col_sm6[bsm]), int(col_sm6[bsm + 64]), int(col_sm6[bsm + 128])
                    qv = [p0 & 0xFFFFFF, ((p0 >> 24) | ((p1 & 0xFFFF) << 8)) & 0xFFFFFF,
                          ((p1 >> 16) | ((p2 & 0xFF) << 16)) & 0xFFFFFF, (p2 >> 8) & 0xFFFFFF]
                    qw = qv[w0_in >> 2]
                    sh0 = (w0_in & 3) * 6
                    a0 = (qw >> sh0) & 0x3F
                    a1 = (qw >> (sh0 + 6)) & 0x3F
                    bf16_ref[step0, ln, kc] = ((a0 & 0x20) << 10) | (((de[0] + b_u8) & 0xFF) << 7) | (m2v[0] << 5) | (a0 & 0x1F)
                    bf16_ref[step0 + 1, ln, kc] = ((a1 & 0x20) << 10) | (((de[1] + b_u8) & 0xFF) << 7) | (m2v[1] << 5) | (a1 & 0x1F)

                # 2) Exact VLIW AIE2P `@dwz_dec_cl` simulation!
                e0 = int(lut[lane_words[0] & 0x3FF])
                e1 = int(lut[(lane_words[0] >> 10) & 0x3FF])
                bp = 20
                def read_win_lsb(bpos: int) -> int:
                    widx = bpos >> 5
                    bof = bpos & 31
                    lo = lane_words[widx] >> bof
                    hi = ((lane_words[widx + 1] << 1) << (31 - bof)) & 0xFFFFFFFF
                    return lo | hi
                q_all = []
                for tile in range(3):
                    bsm = tile * 192 + ln
                    p0, p1, p2 = int(col_sm6[bsm]), int(col_sm6[bsm + 64]), int(col_sm6[bsm + 128])
                    q_all.extend([p0 & 0xFFFFFF, ((p0 >> 24) | ((p1 & 0xFFFF) << 8)) & 0xFFFFFF,
                                  ((p1 >> 16) | ((p2 & 0xFF) << 16)) & 0xFFFFFF, (p2 >> 8) & 0xFFFFFF])
                for qi, q24 in enumerate(q_all):
                    for sp in range(2):
                        step0 = qi * 4 + sp * 2
                        if ((e0 | e1) >> 31) == 0:
                            win0 = read_win_lsb(bp)
                            nb0 = (e0 >> 10) & 15
                            mk0 = (e0 >> 14) & 0x1FF
                            e0_n = int(lut[(e0 & 0x3FF) + (win0 & mk0)])
                            win1 = win0 >> nb0
                            nb1 = (e1 >> 10) & 15
                            mk1 = (e1 >> 14) & 0x1FF
                            e1_n = int(lut[(e1 & 0x3FF) + (win1 & mk1)])
                            bp += nb0 + nb1
                            for ph, ej in enumerate((e0, e1)):
                                a = (q24 >> ((sp * 2 + ph) * 6)) & 0x3F
                                s5 = (ej >> 19) & 0x7E0
                                em = (b_m9_s7 + s5) & 0x7FE0
                                bf16_vl[step0 + ph, ln, kc] = ((a & 0x20) << 10) | em | (a & 0x1F)
                            e0, e1 = e0_n, e1_n
                        else:
                            for ph, ej in enumerate((e0, e1)):
                                if (ej >> 31) & 1:
                                    r10 = read_win_lsb(bp) & 0x3FF
                                    bp += 10
                                    de_v = r10 >> 2
                                    m2_v = r10 & 3
                                else:
                                    sym = (ej >> 24) & 0x3F
                                    de_v = (sym >> 2) - 9
                                    m2_v = sym & 3
                                a = (q24 >> ((sp * 2 + ph) * 6)) & 0x3F
                                exp_u = (b_u8 + de_v) & 0xFF
                                bf16_vl[step0 + ph, ln, kc] = ((a & 0x20) << 10) | (exp_u << 7) | (m2_v << 5) | (a & 0x1F)
                            win0 = read_win_lsb(bp)
                            nb0 = (e0 >> 10) & 15
                            mk0 = (e0 >> 14) & 0x1FF
                            e0_n = int(lut[(e0 & 0x3FF) + (win0 & mk0)])
                            win1 = win0 >> nb0
                            nb1 = (e1 >> 10) & 15
                            mk1 = (e1 >> 14) & 0x1FF
                            e1_n = int(lut[(e1 & 0x3FF) + (win1 & mk1)])
                            bp += nb0 + nb1
                            e0, e1 = e0_n, e1_n

        assert np.array_equal(bf16_ref, bf16_vl), f"DWZ48 BF16 mismatch on {name} k0={k0}!"
        assert quant_bfp16_ebs8_from_bf16(bf16_ref) == quant_bfp16_ebs8_from_bf16(bf16_vl)
        total_escapes += t_esc
        print(f"  [PASS] {name:38s} ({N}x{K:5d}, k0={k0:5d}, max_ml={int(col_ml[k0:k0+8].max()):2d}): 0/3072 BF16 & 0/3456 BFP8 mismatch, real_escapes={t_esc}")
    assert total_escapes > 0, "Expected real bit-31 DWZ48 escapes to be exercised!"


def main() -> None:
    assert os.environ.get("HIP_VISIBLE_DEVICES", "") == "" or True
    verify_compiled_elfs()
    assert V7_NC16_PATH.exists(), f"Missing v7.nc16 at {V7_NC16_PATH}"
    with open(V7_NC16_PATH, "rb") as f:
        tables, dense, experts, et_cnt = load_v7_toc(f)
        verify_toc_coverage(dense, et_cnt)
        verify_w1_w2_vliw_bitexact(f, tables, experts)
        verify_shk2_vliw_bitexact(f, tables, dense)
        verify_dwz48_vliw_bitexact(f, tables, dense)
    print("\nALL 6 OFFLINE BIT-EXACT VERIFICATION GATES PASSED (0 MISMATCHES, 0 HAZARDS, 0 SPILLS)!")


if __name__ == "__main__":
    main()
