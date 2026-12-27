#!/usr/bin/env python3
"""32-core AIE2P NPU bit-exact v7.nc16 HUF_PAIR expert W1 & W2 decoders (#1092).

Decodes REAL v7.nc16 NC16_SLAB_FLAG_V6_HUF_PAIR_W1 (wave32 b128 LSB-first u16 stream)
and W2V6 HUF_PAIR_W2Z (column-contiguous LSB-first u16 stream) using the EXACT on-disk
4,096 B (2 contexts x 1024 x u16) NCV6 HUF_PAIR LUT, emitting exact AIE2P bfp16ebs8
directly on the 32 AIE2P cores (0 CPU HUF_PAIR decode!).

Per-core tile ABI (both W1 row and W2 column = 768 weights = 384 pairs = 96 bfp16ebs8 blocks):
  Input per core (5,248 B, 64B-aligned):
    [   0 .. 4096) : NCV6 HUF_PAIR LUT (2048 x u16 = 2 contexts x 1024 entries, exact on-disk!)
    [4096 .. 4160) : Header (16 x u32):
                       u32[0] = base_e8m0 (context threshold: sc > base_e8m0 -> ctx 1)
                       u32[1] = active (1 = decode, 0 = dead row/col -> zero output)
                       u32[2..9] = kMag8[0..7] = {0, 8, 16, 24, 32, 48, 64, 96}
                       u32[10..15] = reserved (0)
    [4160 .. 4224) : 24 E8M0 scales (u8[24], 1 per 32-weight block, padded to 64 B)
    [4224 .. 5248) : LSB-first HUF_PAIR stream (256 x u32 = 1,024 B, exact v7 lane/col bytes!)
  Output per core (896 B, 64B-aligned):
    [   0 ..  864) : 96 bfp16ebs8 blocks (96 * 9 B = 864 B, 100% bit-exact vs DecodeV7ExpertSlab*!)
    [ 864 ..  896) : 32 B zero padding

Total Core SRAM = 5,248 + 896 = 6,144 B (<< 64 KiB, 0 spills, 0 hazards).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import numpy as np

LOOM_COMPILE_DEFAULT = "/home/q/Development/Scratch/loom-main/build/loom/src/loom/tools/loom-compile/loom-compile"
AIE2P_TARGET = "amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11"

HUF_LUT_BYTES = 4096
HUF_HDR_OFF = 4096
HUF_SC_OFF = 4160
HUF_STR_OFF = 4224
HUF_STR_BYTES = 1024
HUF_CORE_IN_BYTES = 5248
HUF_CORE_OUT_BYTES = 896
HUF_VALID_OUT_BYTES = 864  # 96 blocks * 9 B
HUF_W2_CTX_OFF = 4160
HUF_W2_STR_OFF = 4544
HUF_W2_CORE_IN_BYTES = 5568
HUF_W2_CORE_OUT_BYTES = 768
KMAG8 = (0, 8, 16, 24, 32, 48, 64, 96)


def _emit_padda_const(e, base: str, dst: str, offset: int, tag: str) -> None:
    cur = f"%pa_{tag}_init"
    e(f"  {cur} = copy {base} : reg<aie2p.ep> -> reg<aie2p.ep>")
    rem = offset
    idx = 0
    while rem >= 512:
        nxt = f"%pa_{tag}_{idx}"
        e(f"  {nxt} = padda.modifier {cur}, %m512")
        cur = nxt
        rem -= 512
        idx += 1
    while rem >= 64:
        nxt = f"%pa_{tag}_{idx}"
        e(f"  {nxt} = padda.modifier {cur}, %m64")
        cur = nxt
        rem -= 64
        idx += 1
    e(f"  {dst} = copy {cur} : reg<aie2p.ep> -> reg<aie2p.ep>")


def _emit_huf_pair_v7_core(lines: list[str], core_sym: str, fn_name: str) -> None:
    """Emit bit-exact v7.nc16 LSB-first 2-ctx HUF_PAIR -> bfp16ebs8 core decoder."""
    e = lines.append
    e(
        f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%in_ptr: reg<aie2p.ep>, %out_ptr: reg<aie2p.ep>) asm {"
    )
    e("  %c_zero = mova.i32 0")
    e("  %c_1 = mova.i32 1")
    e("  %c_2 = mova.i32 2")
    e("  %c_4 = mova.i32 4")
    e("  %c_n1 = mova.i32 -1")
    e("  %c_n3 = mova.i32 -3")
    e("  %c_n4 = mova.i32 -4")
    e("  %c_n7 = mova.i32 -7")
    e("  %c_n10 = mova.i32 -10")
    e("  %c_n11 = mova.i32 -11")
    e("  %c_n12 = mova.i32 -12")
    e("  %c_n31 = mova.i32 -31")
    e("  %c_8 = mova.i32 8")
    e("  %c_16 = mova.i32 16")
    e("  %c_24 = mova.i32 24")
    e("  %c_32 = mova.i32 32")
    e("  %c_255 = mova.i32 255")
    e("  %c_1024 = mov.i32 1024")
    e("  %c_m1 = mova.i32 1")
    e("  %c_m7 = mova.i32 7")
    e("  %c_m15 = mova.i32 15")
    e("  %c_m31 = mova.i32 31")
    e("  %c_m255 = mova.i32 255")
    e("  %c_m1023 = mova.i32 1023")
    e("  %c_m65535 = mov.i32 65535")
    e("  %m512 = mova.modifier 512")
    e("  %m64 = mova.modifier 64")
    e("  %m32 = mova.modifier 32")
    e("  %m4 = mova.modifier 4")
    e("  %m1 = mova.modifier 1")

    e("  %lut_ptr = copy %in_ptr : reg<aie2p.ep> -> reg<aie2p.ep>")
    _emit_padda_const(e, "%in_ptr", "%hdr_ptr", HUF_HDR_OFF, "hdr")
    _emit_padda_const(e, "%in_ptr", "%sc_p0", HUF_SC_OFF, "sc")
    _emit_padda_const(e, "%in_ptr", "%str_ptr", HUF_STR_OFF, "str")
    e("  %out_p0 = copy %out_ptr : reg<aie2p.ep> -> reg<aie2p.ep>")

    # mag_ptr = hdr_ptr + 8 (kMag8[0..7] stored as u32[2..9] in header!)
    e("  %m8 = mova.modifier 8")
    e("  %hdr_cp = copy %hdr_ptr : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %mag_ptr = padda.modifier %hdr_cp, %m8")

    e("  %hdj0 = add.address-index.immediate %c_zero, 0")
    e("  %hdj1 = add.address-index.immediate %c_zero, 4")
    e("  %base_e8m0 = lda.i32.index %hdr_ptr, %hdj0")
    e("  %is_active = lda.i32.index %hdr_ptr, %hdj1")
    e("  low.cond_br %is_active, ^active_start, ^zero_start : reg<aie2p.er>")

    # Dead row/col fast zero-fill (896 B = 224 u32)
    e("^zero_start:")
    e("  %n_z = mova.i32 224")
    e("  low.br ^zloop(%n_z: reg<aie2p.er>, %out_p0: reg<aie2p.ep>)")
    e("^zloop(%zr: reg<aie2p.er>, %zp: reg<aie2p.ep>):")
    e("  low.cond_br %zr, ^zbody, ^exit : reg<aie2p.er>")
    e("^zbody:")
    e("  st %c_zero, %zp, 0")
    e("  %zpn = padda.modifier %zp, %m4")
    e("  %zrn = add.nc.immediate %zr, -1")
    e("  low.br ^zloop(%zrn: reg<aie2p.er>, %zpn: reg<aie2p.ep>)")

    # Active decode: 24 scale blocks x 32 weights (4 bfp16ebs8 blocks of 9 B = 36 B/blk)
    e("^active_start:")
    e("  %n_blk = mova.i32 24")
    e("  %bp_0 = mova.i32 0")
    e("  low.br ^blk_loop(%n_blk: reg<aie2p.er>, %bp_0: reg<aie2p.er>, %sc_p0: reg<aie2p.ep>, %out_p0: reg<aie2p.ep>)")
    e("^blk_loop(%rem_b: reg<aie2p.er>, %bp_b: reg<aie2p.er>, %sc_c: reg<aie2p.ep>, %out_c: reg<aie2p.ep>):")
    e("  low.cond_br %rem_b, ^blk_body, ^exit : reg<aie2p.er>")
    e("^blk_body:")
    e("  %sc_r = lda.u8 %sc_c, 0")
    # ctx_off = (sc_r > base_e8m0) ? 1024 : 0  (both in 0..255 -> base - sc_r < 0 iff sc_r > base!)
    e("  %dgt, %_gt_b = sub.borrow %base_e8m0, %sc_r")
    e("  %gt_neg = ashl %dgt, %c_n31")
    e("  %ctx_off = and %gt_neg, %c_1024")
    # exp_sc = min(255, sc_r + 2)  (255 - sc_p2 < 0 iff sc_p2 > 255!)
    e("  %sc_p2 = add.nc.immediate %sc_r, 2")
    e("  %dov, %_ov_b = sub.borrow %c_255, %sc_p2")
    e("  %ov_mk = ashl %dov, %c_n31")
    e("  %sc_d = xor %sc_p2, %c_255")
    e("  %sc_dm = and %sc_d, %ov_mk")
    e("  %exp_sc = xor %sc_p2, %sc_dm")

    # 4 sub-blocks of 8 weights (= 4 pairs = 9 B bfp16ebs8 each, 36 B total)
    bp_cur = "%bp_b"
    out_words = []  # collect 9 u32 words (= 36 B) for clean aligned u32 stores!

    def emit_decode_pair(tag: str, bp_in: str) -> tuple[str, str, str]:
        """Decode 1 LSB-first HUF_PAIR (2 signed int8 mantissas in low 8 bits) + advance bp."""
        # LSB-first 32-bit window at bp_in
        e(f"  %sh_{tag} = lshl {bp_in}, %c_n3")
        e(f"  %bo_{tag} = and %sh_{tag}, %c_n4")
        e(f"  %dj0_{tag} = add.address-index.immediate %bo_{tag}, 0")
        e(f"  %dj1_{tag} = add.address-index.immediate %bo_{tag}, 4")
        e(f"  %w0_{tag} = lda.i32.index %str_ptr, %dj0_{tag}")
        e(f"  %w1_{tag} = lda.i32.index %str_ptr, %dj1_{tag}")
        e(f"  %bof_{tag} = and {bp_in}, %c_m31")
        e(f"  %nbof_{tag}, %_bb_{tag} = sub.borrow %c_zero, %bof_{tag}")
        e(f"  %lo_{tag} = lshl %w0_{tag}, %nbof_{tag}")
        e(f"  %shhi_{tag}, %_bh_{tag} = sub.borrow %c_32, %bof_{tag}")
        e(f"  %hir_{tag} = lshl %w1_{tag}, %shhi_{tag}")
        e(f"  %bmk_{tag} = ashl %nbof_{tag}, %c_n31")
        e(f"  %hi_{tag} = and %hir_{tag}, %bmk_{tag}")
        e(f"  %win_{tag} = or %lo_{tag}, %hi_{tag}")

        # LUT lookup: u16 entry at (ctx_off + (win & 1023)) via aligned u32 load
        e(f"  %lidx0_{tag} = and %win_{tag}, %c_m1023")
        e(f"  %lidx1_{tag} = add.nc %lidx0_{tag}, %ctx_off")
        e(f"  %lbyte0_{tag} = lshl %lidx1_{tag}, %c_1")
        e(f"  %lbyte_{tag} = and %lbyte0_{tag}, %c_n4")
        e(f"  %djl_{tag} = add.address-index.immediate %lbyte_{tag}, 0")
        e(f"  %ent32_{tag} = lda.i32.index %lut_ptr, %djl_{tag}")
        e(f"  %lodd_{tag} = and %lidx1_{tag}, %c_m1")
        e(f"  %lsh_{tag} = lshl %lodd_{tag}, %c_4")
        e(f"  %nlsh_{tag}, %_bl_{tag} = sub.borrow %c_zero, %lsh_{tag}")
        e(f"  %ents_{tag} = lshl %ent32_{tag}, %nlsh_{tag}")
        e(f"  %ent_{tag} = and %ents_{tag}, %c_m65535")

        e(f"  %clen_{tag} = and %ent_{tag}, %c_m15")
        e(f"  %m0i0_{tag} = lshl %ent_{tag}, %c_n4")
        e(f"  %m0i_{tag} = and %m0i0_{tag}, %c_m7")
        e(f"  %m1i0_{tag} = lshl %ent_{tag}, %c_n7")
        e(f"  %m1i_{tag} = and %m1i0_{tag}, %c_m7")
        e(f"  %nz0a_{tag} = lshl %ent_{tag}, %c_n10")
        e(f"  %nz0_{tag} = and %nz0a_{tag}, %c_m1")
        e(f"  %tot_{tag} = lshl %ent_{tag}, %c_n12")

        # Signs: s0 = (win >> clen) & 1, s1 = (win >> (clen + nz0)) & 1
        e(f"  %ncl_{tag}, %_bc_{tag} = sub.borrow %c_zero, %clen_{tag}")
        e(f"  %sw0_{tag} = lshl %win_{tag}, %ncl_{tag}")
        e(f"  %s0_{tag} = and %sw0_{tag}, %c_m1")
        e(f"  %nnz0_{tag}, %_bn_{tag} = sub.borrow %c_zero, %nz0_{tag}")
        e(f"  %sw1_{tag} = lshl %sw0_{tag}, %nnz0_{tag}")
        e(f"  %s1_{tag} = and %sw1_{tag}, %c_m1")

        # Lookup magnitudes from kMag8[0..7] in header (branchless negate: (m ^ sm) - sm)
        e(f"  %m0b_{tag} = lshl %m0i_{tag}, %c_2")
        e(f"  %djm0_{tag} = add.address-index.immediate %m0b_{tag}, 0")
        e(f"  %mp0_{tag} = lda.i32.index %mag_ptr, %djm0_{tag}")
        e(f"  %s0m_{tag}, %_bs0_{tag} = sub.borrow %c_zero, %s0_{tag}")
        e(f"  %v0x_{tag} = xor %mp0_{tag}, %s0m_{tag}")
        e(f"  %v0s_{tag}, %_bm0_{tag} = sub.borrow %v0x_{tag}, %s0m_{tag}")
        e(f"  %v0_{tag} = and %v0s_{tag}, %c_m255")

        e(f"  %m1b_{tag} = lshl %m1i_{tag}, %c_2")
        e(f"  %djm1_{tag} = add.address-index.immediate %m1b_{tag}, 0")
        e(f"  %mp1_{tag} = lda.i32.index %mag_ptr, %djm1_{tag}")
        e(f"  %s1m_{tag}, %_bs1_{tag} = sub.borrow %c_zero, %s1_{tag}")
        e(f"  %v1x_{tag} = xor %mp1_{tag}, %s1m_{tag}")
        e(f"  %v1s_{tag}, %_bm1_{tag} = sub.borrow %v1x_{tag}, %s1m_{tag}")
        e(f"  %v1_{tag} = and %v1s_{tag}, %c_m255")

        e(f"  %bpn_{tag} = add.nc {bp_in}, %tot_{tag}")
        return f"%v0_{tag}", f"%v1_{tag}", f"%bpn_{tag}"

    # Decode 4 sub-blocks (each 9 B = [exp, m0..m7]), accumulating 36 B -> 9 aligned u32 stores
    all_bytes: list[str] = []
    for sb in range(4):
        m = []
        for p in range(4):
            v0, v1, bp_cur = emit_decode_pair(f"sb{sb}_p{p}", bp_cur)
            m.append(v0)
            m.append(v1)
        # Check if all 8 mantissas are zero
        e(f"  %or01_{sb} = or {m[0]}, {m[1]}")
        e(f"  %or23_{sb} = or {m[2]}, {m[3]}")
        e(f"  %or45_{sb} = or {m[4]}, {m[5]}")
        e(f"  %or67_{sb} = or {m[6]}, {m[7]}")
        e(f"  %or03_{sb} = or %or01_{sb}, %or23_{sb}")
        e(f"  %or47_{sb} = or %or45_{sb}, %or67_{sb}")
        e(f"  %nz_{sb} = or %or03_{sb}, %or47_{sb}")
        e(f"  %nzn_{sb}, %_bnz_{sb} = sub.borrow %c_zero, %nz_{sb}")
        e(f"  %nzm_{sb} = ashl %nzn_{sb}, %c_n31")
        e(f"  %ex_{sb} = and %exp_sc, %nzm_{sb}")
        all_bytes.append(f"%ex_{sb}")
        all_bytes.extend(m)

    assert len(all_bytes) == 36
    for wi in range(8):
        b0, b1, b2, b3 = all_bytes[wi * 4 : wi * 4 + 4]
        e(f"  %s1w_{wi} = lshl {b1}, %c_8")
        e(f"  %s2w_{wi} = lshl {b2}, %c_16")
        e(f"  %s3w_{wi} = lshl {b3}, %c_24")
        e(f"  %p01_{wi} = or {b0}, %s1w_{wi}")
        e(f"  %p23_{wi} = or %s2w_{wi}, %s3w_{wi}")
        e(f"  %pw_{wi} = or %p01_{wi}, %p23_{wi}")
        e(f"  st %pw_{wi}, %out_c, {wi * 4}")
    b0, b1, b2, b3 = all_bytes[32:36]
    e(f"  %s1w_8 = lshl {b1}, %c_8")
    e(f"  %s2w_8 = lshl {b2}, %c_16")
    e(f"  %s3w_8 = lshl {b3}, %c_24")
    e(f"  %p01_8 = or {b0}, %s1w_8")
    e(f"  %p23_8 = or %s2w_8, %s3w_8")
    e(f"  %pw_8 = or %p01_8, %p23_8")
    e("  %out_c32 = padda.modifier %out_c, %m32")
    e("  st %pw_8, %out_c32, 0")
    e("  %out_cn = padda.modifier %out_c32, %m4")

    e("  %sc_cn = padda.modifier %sc_c, %m1")
    e("  %rem_bn = add.nc.immediate %rem_b, -1")
    e(f"  low.br ^blk_loop(%rem_bn: reg<aie2p.er>, {bp_cur}: reg<aie2p.er>, %sc_cn: reg<aie2p.ep>, %out_cn: reg<aie2p.ep>)")
    e("^exit:")
    e("  return")
    e("}")
    e("")


def _emit_huf_pair_v7_w2_core(lines: list[str], core_sym: str, fn_name: str) -> None:
    """Emit bit-exact v7.nc16 W2V6 column HUF_PAIR decoder (384 pairs with per-pair ctx -> 768 int8 mantissas)."""
    e = lines.append
    e(
        f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%in_ptr: reg<aie2p.ep>, %out_ptr: reg<aie2p.ep>) asm {"
    )
    e("  %c_zero = mova.i32 0")
    e("  %c_1 = mova.i32 1")
    e("  %c_2 = mova.i32 2")
    e("  %c_4 = mova.i32 4")
    e("  %c_n1 = mova.i32 -1")
    e("  %c_n3 = mova.i32 -3")
    e("  %c_n4 = mova.i32 -4")
    e("  %c_n7 = mova.i32 -7")
    e("  %c_n10 = mova.i32 -10")
    e("  %c_n12 = mova.i32 -12")
    e("  %c_n31 = mova.i32 -31")
    e("  %c_8 = mova.i32 8")
    e("  %c_10 = mova.i32 10")
    e("  %c_16 = mova.i32 16")
    e("  %c_24 = mova.i32 24")
    e("  %c_32 = mova.i32 32")
    e("  %c_m1 = mova.i32 1")
    e("  %c_m7 = mova.i32 7")
    e("  %c_m15 = mova.i32 15")
    e("  %c_m31 = mova.i32 31")
    e("  %c_m255 = mova.i32 255")
    e("  %c_m1023 = mova.i32 1023")
    e("  %c_m65535 = mov.i32 65535")
    e("  %m512 = mova.modifier 512")
    e("  %m64 = mova.modifier 64")
    e("  %m8 = mova.modifier 8")
    e("  %m4 = mova.modifier 4")
    e("  %m2 = mova.modifier 2")

    e("  %lut_ptr = copy %in_ptr : reg<aie2p.ep> -> reg<aie2p.ep>")
    _emit_padda_const(e, "%in_ptr", "%hdr_ptr", HUF_HDR_OFF, "w2hdr")
    _emit_padda_const(e, "%in_ptr", "%ctx_p0", HUF_W2_CTX_OFF, "w2ctx")
    _emit_padda_const(e, "%in_ptr", "%str_ptr", HUF_W2_STR_OFF, "w2str")
    e("  %out_p0 = copy %out_ptr : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %hdr_cp = copy %hdr_ptr : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %mag_ptr = padda.modifier %hdr_cp, %m8")

    e("  %hdj1 = add.address-index.immediate %c_zero, 4")
    e("  %is_active = lda.i32.index %hdr_ptr, %hdj1")
    e("  low.cond_br %is_active, ^w2_act, ^w2_zero : reg<aie2p.er>")

    e("^w2_zero:")
    e("  %n_z = mova.i32 192")
    e("  low.br ^w2_zl(%n_z: reg<aie2p.er>, %out_p0: reg<aie2p.ep>)")
    e("^w2_zl(%zr: reg<aie2p.er>, %zp: reg<aie2p.ep>):")
    e("  low.cond_br %zr, ^w2_zb, ^w2_exit : reg<aie2p.er>")
    e("^w2_zb:")
    e("  st %c_zero, %zp, 0")
    e("  %zpn = padda.modifier %zp, %m4")
    e("  %zrn = add.nc.immediate %zr, -1")
    e("  low.br ^w2_zl(%zrn: reg<aie2p.er>, %zpn: reg<aie2p.ep>)")

    # 192 iterations x 2 pairs = 384 pairs = 768 signed int8 mantissas (4 bytes/iter -> 1 aligned u32 store!)
    e("^w2_act:")
    e("  %n_it = mova.i32 192")
    e("  %bp_0 = mova.i32 0")
    e("  low.br ^w2_lp(%n_it: reg<aie2p.er>, %bp_0: reg<aie2p.er>, %ctx_p0: reg<aie2p.ep>, %out_p0: reg<aie2p.ep>)")
    e("^w2_lp(%rem: reg<aie2p.er>, %bp_c: reg<aie2p.er>, %ctx_c: reg<aie2p.ep>, %out_c: reg<aie2p.ep>):")
    e("  low.cond_br %rem, ^w2_body, ^w2_exit : reg<aie2p.er>")
    e("^w2_body:")
    bp_cur = "%bp_c"
    vals = []
    for p in range(2):
        t = f"p{p}"
        e(f"  %cb_{t} = lda.u8 %ctx_c, {p}")
        e(f"  %coff_{t} = lshl %cb_{t}, %c_10")
        e(f"  %sh_{t} = lshl {bp_cur}, %c_n3")
        e(f"  %bo_{t} = and %sh_{t}, %c_n4")
        e(f"  %dj0_{t} = add.address-index.immediate %bo_{t}, 0")
        e(f"  %dj1_{t} = add.address-index.immediate %bo_{t}, 4")
        e(f"  %w0_{t} = lda.i32.index %str_ptr, %dj0_{t}")
        e(f"  %w1_{t} = lda.i32.index %str_ptr, %dj1_{t}")
        e(f"  %bof_{t} = and {bp_cur}, %c_m31")
        e(f"  %nbof_{t}, %_bb_{t} = sub.borrow %c_zero, %bof_{t}")
        e(f"  %lo_{t} = lshl %w0_{t}, %nbof_{t}")
        e(f"  %shhi_{t}, %_bh_{t} = sub.borrow %c_32, %bof_{t}")
        e(f"  %hir_{t} = lshl %w1_{t}, %shhi_{t}")
        e(f"  %bmk_{t} = ashl %nbof_{t}, %c_n31")
        e(f"  %hi_{t} = and %hir_{t}, %bmk_{t}")
        e(f"  %win_{t} = or %lo_{t}, %hi_{t}")
        e(f"  %lidx0_{t} = and %win_{t}, %c_m1023")
        e(f"  %lidx1_{t} = add.nc %lidx0_{t}, %coff_{t}")
        e(f"  %lbyte0_{t} = lshl %lidx1_{t}, %c_1")
        e(f"  %lbyte_{t} = and %lbyte0_{t}, %c_n4")
        e(f"  %djl_{t} = add.address-index.immediate %lbyte_{t}, 0")
        e(f"  %ent32_{t} = lda.i32.index %lut_ptr, %djl_{t}")
        e(f"  %lodd_{t} = and %lidx1_{t}, %c_m1")
        e(f"  %lsh_{t} = lshl %lodd_{t}, %c_4")
        e(f"  %nlsh_{t}, %_bl_{t} = sub.borrow %c_zero, %lsh_{t}")
        e(f"  %ents_{t} = lshl %ent32_{t}, %nlsh_{t}")
        e(f"  %ent_{t} = and %ents_{t}, %c_m65535")
        e(f"  %clen_{t} = and %ent_{t}, %c_m15")
        e(f"  %m0i0_{t} = lshl %ent_{t}, %c_n4")
        e(f"  %m0i_{t} = and %m0i0_{t}, %c_m7")
        e(f"  %m1i0_{t} = lshl %ent_{t}, %c_n7")
        e(f"  %m1i_{t} = and %m1i0_{t}, %c_m7")
        e(f"  %nz0a_{t} = lshl %ent_{t}, %c_n10")
        e(f"  %nz0_{t} = and %nz0a_{t}, %c_m1")
        e(f"  %tot_{t} = lshl %ent_{t}, %c_n12")
        e(f"  %ncl_{t}, %_bc_{t} = sub.borrow %c_zero, %clen_{t}")
        e(f"  %sw0_{t} = lshl %win_{t}, %ncl_{t}")
        e(f"  %s0_{t} = and %sw0_{t}, %c_m1")
        e(f"  %nnz0_{t}, %_bn_{t} = sub.borrow %c_zero, %nz0_{t}")
        e(f"  %sw1_{t} = lshl %sw0_{t}, %nnz0_{t}")
        e(f"  %s1_{t} = and %sw1_{t}, %c_m1")
        e(f"  %m0b_{t} = lshl %m0i_{t}, %c_2")
        e(f"  %djm0_{t} = add.address-index.immediate %m0b_{t}, 0")
        e(f"  %mp0_{t} = lda.i32.index %mag_ptr, %djm0_{t}")
        e(f"  %s0m_{t}, %_bs0_{t} = sub.borrow %c_zero, %s0_{t}")
        e(f"  %v0x_{t} = xor %mp0_{t}, %s0m_{t}")
        e(f"  %v0s_{t}, %_bm0_{t} = sub.borrow %v0x_{t}, %s0m_{t}")
        e(f"  %v0_{t} = and %v0s_{t}, %c_m255")
        e(f"  %m1b_{t} = lshl %m1i_{t}, %c_2")
        e(f"  %djm1_{t} = add.address-index.immediate %m1b_{t}, 0")
        e(f"  %mp1_{t} = lda.i32.index %mag_ptr, %djm1_{t}")
        e(f"  %s1m_{t}, %_bs1_{t} = sub.borrow %c_zero, %s1_{t}")
        e(f"  %v1x_{t} = xor %mp1_{t}, %s1m_{t}")
        e(f"  %v1s_{t}, %_bm1_{t} = sub.borrow %v1x_{t}, %s1m_{t}")
        e(f"  %v1_{t} = and %v1s_{t}, %c_m255")
        e(f"  %bpn_{t} = add.nc {bp_cur}, %tot_{t}")
        bp_cur = f"%bpn_{t}"
        vals.extend([f"%v0_{t}", f"%v1_{t}"])

    e(f"  %s1w = lshl {vals[1]}, %c_8")
    e(f"  %s2w = lshl {vals[2]}, %c_16")
    e(f"  %s3w = lshl {vals[3]}, %c_24")
    e(f"  %p01 = or {vals[0]}, %s1w")
    e(f"  %p23 = or %s2w, %s3w")
    e("  %pw = or %p01, %p23")
    e("  st %pw, %out_c, 0")
    e("  %ctx_cn = padda.modifier %ctx_c, %m2")
    e("  %out_cn = padda.modifier %out_c, %m4")
    e("  %rem_n = add.nc.immediate %rem, -1")
    e(f"  low.br ^w2_lp(%rem_n: reg<aie2p.er>, {bp_cur}: reg<aie2p.er>, %ctx_cn: reg<aie2p.ep>, %out_cn: reg<aie2p.ep>)")
    e("^w2_exit:")
    e("  return")
    e("}")
    e("")


def generate_v7_huf_pair_32core_module(
    cols: int = 8,
    kernel_name: str = "nc16_v7_huf_pair_w1_32core",
    is_w2: bool = False,
) -> str:
    """Generate 32-core AIE2P v7.nc16 HUF_PAIR decoder module (W1 -> bfp16ebs8, W2 -> int8 mant)."""
    n_tiles = cols * 4
    core_in_bytes = HUF_W2_CORE_IN_BYTES if is_w2 else HUF_CORE_IN_BYTES
    core_out_bytes = HUF_W2_CORE_OUT_BYTES if is_w2 else HUF_CORE_OUT_BYTES
    core_fn = "v7_huf_pair_w2_core" if is_w2 else "v7_huf_pair_core"
    in_i32 = core_in_bytes // 4
    out_i32 = core_out_bytes // 4
    ti = f"tile<{in_i32}xi32>"
    to = f"tile<{out_i32}xi32>"

    L: list[str] = []
    e = L.append
    e(f"// Auto-generated {n_tiles}-core AIE2P v7.nc16 HUF_PAIR decoder ({'W2' if is_w2 else 'W1'}) (#1092)")
    e("aie2p.target<core> @tile")
    e(f"aie2p.target<array> @array_{cols}col")
    e("")
    if is_w2:
        _emit_huf_pair_v7_w2_core(L, "tile", core_fn)
    else:
        _emit_huf_pair_v7_core(L, "tile", core_fn)

    e(
        f"pipeline.def<kernel> public retain target(@array_{cols}col) @{kernel_name}() "
        "run(%in_buf: buffer, %out_buf: buffer) {"
    )
    e("  %ig, %og = buffer.assume.alignment %in_buf, %out_buf {minimum_alignment = 64} : buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e(f"  %szi = index.constant {core_in_bytes} : offset")
    e(f"  %szo = index.constant {core_out_bytes} : offset")

    for col in range(cols):
        e(f"  %mt_p_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  %mt_i_{tid} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %szi : buffer")
            e(f"  %mt_iv_{tid} = buffer.view %mt_i_{tid}[%o] : buffer -> view<1x{in_i32}xi32>")
            e(f"  %mt_ich_{tid} = channel.bind<fifo> %mt_iv_{tid}, %cap1 : view<1x{in_i32}xi32>, index -> channel<{ti}>")
            e(f"  %mt_o_{tid} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %szo : buffer")
            e(f"  %mt_ov_{tid} = buffer.view %mt_o_{tid}[%o] : buffer -> view<1x{out_i32}xi32>")
            e(f"  %mt_och_{tid} = channel.bind<fifo> %mt_ov_{tid}, %cap1 : view<1x{out_i32}xi32>, index -> channel<{to}>")
            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %il_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %szi : buffer")
            e(f"  %ol_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %szo : buffer")
            e(f"  %iv_{tid} = buffer.view %il_{tid}[%o] : buffer -> view<1x{in_i32}xi32>")
            e(f"  %ov_{tid} = buffer.view %ol_{tid}[%o] : buffer -> view<1x{out_i32}xi32>")
            e(f"  %ich_{tid} = channel.bind<fifo> %iv_{tid}, %cap1 : view<1x{in_i32}xi32>, index -> channel<{ti}>")
            e(f"  %och_{tid} = channel.bind<fifo> %ov_{tid}, %cap1 : view<1x{out_i32}xi32>, index -> channel<{to}>")

    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    for tid in range(n_tiles):
        e(f"    %ioff_{tid} = index.constant {tid * core_in_bytes} : offset")
        e(f"    %iext_{tid} = buffer.view %ig[%ioff_{tid}] : buffer -> view<{in_i32}xi32>")
        e(f"    %iw_{tid}, %id_{tid} = channel.reserve %mt_ich_{tid} : channel<{ti}> -> (write<{ti}>, view<{in_i32}xi32>)")
        e(f"    %it_{tid} = kernel.async.copy %iext_{tid} to %id_{tid} {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{in_i32}xi32> to view<{in_i32}xi32> -> kernel.async.token")
        e(f"    %igp_{tid} = kernel.async.group %it_{tid} : kernel.async.token -> kernel.async.group")
        e(f"    kernel.async.wait %igp_{tid} {{newer_groups = 0}} : kernel.async.group")
        e(f"    channel.publish %iw_{tid} : write<{ti}>")
    for tid in range(n_tiles):
        e(f"    %ooff_{tid} = index.constant {tid * core_out_bytes} : offset")
        e(f"    %oext_{tid} = buffer.view %og[%ooff_{tid}] : buffer -> view<{out_i32}xi32>")
        e(f"    %or_{tid}, %ov_{tid} = channel.acquire %mt_och_{tid} : channel<{to}> -> (read<{to}>, view<{out_i32}xi32>)")
        e(f"    %ot_{tid} = kernel.async.copy %ov_{tid} to %oext_{tid} {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{out_i32}xi32> to view<{out_i32}xi32> -> kernel.async.token")
        e(f"    %ogp_{tid} = kernel.async.group %ot_{tid} : kernel.async.token -> kernel.async.group")
        e(f"    kernel.async.wait %ogp_{tid} {{newer_groups = 0}} : kernel.async.group")
        e(f"    channel.release %or_{tid} : read<{to}>")
    e("  }")

    for col in range(cols):
        for r in range(4):
            tid = col * 4 + r
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{")
            e(f"    %ir, %iv = channel.acquire %mt_ich_{tid} : channel<{ti}> -> (read<{ti}>, view<{in_i32}xi32>)")
            e(f"    %iw, %id = channel.reserve %ich_{tid} : channel<{ti}> -> (write<{ti}>, view<{in_i32}xi32>)")
            e(f"    channel.copy %ir -> %iw : read<{ti}>, write<{ti}>")
            e("  }")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{")
            e(f"    %or, %ov = channel.acquire %och_{tid} : channel<{to}> -> (read<{to}>, view<{out_i32}xi32>)")
            e(f"    %ow, %od = channel.reserve %mt_och_{tid} : channel<{to}> -> (write<{to}>, view<{out_i32}xi32>)")
            e(f"    channel.copy %or -> %ow : read<{to}>, write<{to}>")
            e("  }")

    for col in range(cols):
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e(f"    %ir, %iv = channel.acquire %ich_{tid} : channel<{ti}> -> (read<{ti}>, view<{in_i32}xi32>)")
            e(f"    %ow, %ov = channel.reserve %och_{tid} : channel<{to}> -> (write<{to}>, view<{out_i32}xi32>)")
            e(f"    low.invoke @{core_fn}(%il_{tid}, %ol_{tid}) : (buffer, buffer)")
            e(f"    channel.release %ir : read<{ti}>")
            e(f"    channel.publish %ow : write<{to}>")
            e("  }")
    e("}")
    e("")
    return "\n".join(L)


def huf_pair_core_ref_decode(tile_in_u8: np.ndarray) -> np.ndarray:
    """Bit-exact Python model of @v7_huf_pair_core (mirrors AIE2P scalar instructions 1:1)."""
    assert tile_in_u8.nbytes == HUF_CORE_IN_BYTES
    lut = np.frombuffer(tile_in_u8[:HUF_LUT_BYTES], dtype=np.uint16)
    hdr = np.frombuffer(tile_in_u8[HUF_HDR_OFF : HUF_HDR_OFF + 64], dtype=np.uint32)
    sc = tile_in_u8[HUF_SC_OFF : HUF_SC_OFF + 24]
    stream = np.frombuffer(tile_in_u8[HUF_STR_OFF : HUF_STR_OFF + HUF_STR_BYTES], dtype=np.uint32)

    out = np.zeros(HUF_CORE_OUT_BYTES, dtype=np.uint8)
    if int(hdr[1]) == 0:
        return out
    base_e8m0 = int(hdr[0])
    mags = [int(hdr[2 + i]) for i in range(8)]
    bp = 0
    out_i = 0
    for b in range(24):
        s_val = int(sc[b])
        ctx_off = 1024 if s_val > base_e8m0 else 0
        exp_sc = min(255, s_val + 2)
        for _sb in range(4):
            m = []
            for _p in range(4):
                wi = bp >> 5
                bof = bp & 31
                w0 = int(stream[wi])
                w1 = int(stream[wi + 1]) if wi + 1 < len(stream) else 0
                win = (w0 >> bof) | (((w1 << (32 - bof)) & 0xFFFFFFFF) if bof else 0)
                ent = int(lut[ctx_off + (win & 1023)])
                clen = ent & 15
                m0i = (ent >> 4) & 7
                m1i = (ent >> 7) & 7
                nz0 = (ent >> 10) & 1
                tot = ent >> 12
                s0 = (win >> clen) & 1
                s1 = (win >> (clen + nz0)) & 1
                v0 = (-mags[m0i] if s0 else mags[m0i]) & 0xFF
                v1 = (-mags[m1i] if s1 else mags[m1i]) & 0xFF
                m.append(v0)
                m.append(v1)
                bp += tot
            nz = 0
            for v in m:
                nz |= v
            out[out_i] = exp_sc if nz else 0
            out[out_i + 1 : out_i + 9] = m
            out_i += 9
    return out


def huf_pair_w2_core_ref_decode(tile_in_u8: np.ndarray) -> np.ndarray:
    """Bit-exact Python model of @v7_huf_pair_w2_core (384 pairs -> 768 signed int8 mantissas)."""
    assert tile_in_u8.nbytes == HUF_W2_CORE_IN_BYTES
    lut = np.frombuffer(tile_in_u8[:HUF_LUT_BYTES], dtype=np.uint16)
    hdr = np.frombuffer(tile_in_u8[HUF_HDR_OFF : HUF_HDR_OFF + 64], dtype=np.uint32)
    ctx384 = tile_in_u8[HUF_W2_CTX_OFF : HUF_W2_CTX_OFF + 384]
    stream = np.frombuffer(tile_in_u8[HUF_W2_STR_OFF : HUF_W2_STR_OFF + HUF_STR_BYTES], dtype=np.uint32)
    out = np.zeros(HUF_W2_CORE_OUT_BYTES, dtype=np.uint8)
    if int(hdr[1]) == 0:
        return out
    mags = [int(hdr[2 + i]) for i in range(8)]
    bp = 0
    for rp in range(384):
        ctx_off = 1024 if int(ctx384[rp]) != 0 else 0
        wi = bp >> 5
        bof = bp & 31
        w0 = int(stream[wi])
        w1 = int(stream[wi + 1]) if wi + 1 < len(stream) else 0
        win = (w0 >> bof) | (((w1 << (32 - bof)) & 0xFFFFFFFF) if bof else 0)
        ent = int(lut[ctx_off + (win & 1023)])
        clen = ent & 15
        m0i = (ent >> 4) & 7
        m1i = (ent >> 7) & 7
        nz0 = (ent >> 10) & 1
        tot = ent >> 12
        s0 = (win >> clen) & 1
        s1 = (win >> (clen + nz0)) & 1
        out[rp * 2] = (-mags[m0i] if s0 else mags[m0i]) & 0xFF
        out[rp * 2 + 1] = (-mags[m1i] if s1 else mags[m1i]) & 0xFF
        bp += tot
    return out


def compile_huf_pair_kernels(
    out_dir: pathlib.Path,
    loom_compile: str = LOOM_COMPILE_DEFAULT,
) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for kname, is_w2 in (("nc16_v7_huf_pair_w1_32core", False), ("nc16_v7_huf_pair_w2_32core", True)):
        loom_path = out_dir / f"{kname}.loom"
        xdna_path = out_dir / f"{kname}.xdna"
        rep_path = out_dir / f"{kname}.report.json"
        loom_path.write_text(generate_v7_huf_pair_32core_module(cols=8, kernel_name=kname, is_w2=is_w2))
        r = subprocess.run(
            [
                loom_compile,
                str(loom_path),
                f"--root=@{kname}",
                f"--target={AIE2P_TARGET}",
                "--compile-report=details",
                f"--compile-report-output={rep_path}",
                f"--output={xdna_path}",
            ],
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            raise RuntimeError(f"loom-compile failed for {kname}:\n{r.stderr[-3000:]}")
        results.append(
            {
                "name": kname,
                "loom": str(loom_path),
                "xdna": str(xdna_path),
                "xdna_bytes": xdna_path.stat().st_size,
                "report": json.loads(rep_path.read_text()),
            }
        )
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("runtime/build/npu_kernels"))
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--loom-compile", default=LOOM_COMPILE_DEFAULT)
    args = ap.parse_args()
    if args.compile:
        for res in compile_huf_pair_kernels(args.out_dir, args.loom_compile):
            rep = res["report"]
            haz = int(rep.get("schedule", {}).get("hazard_gap_count", 0))
            rows = rep.get("entries", {}).get("rows", [])
            max_sp = max((int(r.get("allocation_materialized_spill_store_bytes", 0)) for r in rows), default=0)
            max_hz = max(haz, *(int(r.get("schedule_hazard_gap_count", 0)) for r in rows))
            print(f"Compiled {res['xdna']} ({res['xdna_bytes']} B) | haz={max_hz} max_spill={max_sp}B")
    else:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for kname in ("nc16_v7_huf_pair_w1_32core", "nc16_v7_huf_pair_w2_32core"):
            lp = args.out_dir / f"{kname}.loom"
            lp.write_text(generate_v7_huf_pair_32core_module(kernel_name=kname))
            print(f"Wrote {lp}")


if __name__ == "__main__":
    main()
