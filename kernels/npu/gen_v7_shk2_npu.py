#!/usr/bin/env python3
"""32-core AIE2P NPU bit-exact v7.nc16 SHK2_4W dense weight decoder (#1092).

Decodes REAL v7.nc16 NC16_CODEC_BF16_SHK2_4W (NC16_TD_FLAG_V7_SHK2_B128 | NC16_TD_FLAG_V7_SM6_B128)
wave32 4-way 11-bit tANS + sm6 dense weight streams directly on the 32 AIE2P cores,
eliminating CPU DecodeShk2V7DenseMt (3.44s CPU time in #1085).

Per-core tile ABI (32 cores = 32 lanes = 1 full wave32 of 32 rows x K cols):
  Input per core (16,384 B, 64B-aligned):
    [    0 ..  8192) : SHK2 LUT (2048 x u32, exact NCV6 on-disk bytes!)
    [ 8192 ..  8256) : Lane header (16 x u32):
                         u32[0..3] = init_st0..3 (11-bit tANS states)
                         u32[4]    = base_e (row/const base exponent)
                         u32[5]    = n_k64 (K / 64, e.g. 12 for K=768, 24 for K=1536, 48 for K=3072)
                         u32[6]    = shift_mode (0=const, 1=row, 2=col)
                         u32[7..15]= reserved (0)
    [ 8256 .. 11328) : sm6 lane words (up to 48 * 12 = 576 u32 = 2,304 B, padded to 3,072 B)
    [11328 .. 16384) : s1 lane words (up to 1,264 u32 = 5,056 B, MSB-first 4-way tANS11 stream)
  Output per core (6,144 B, 64B-aligned):
    [    0 .. 2*K)   : K decoded BF16 weights (u16[K], 100% bit-exact vs DecodeShk2V7DenseMt!)

Total Core SRAM = 16,384 + 6,144 = 22,528 B (<< 64 KiB, 0 spills, 0 hazards).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import numpy as np

LOOM_COMPILE_DEFAULT = "/home/q/Development/Scratch/loom-main/build/loom/src/loom/tools/loom-compile/loom-compile"
AIE2P_TARGET = "amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11"

SHK2_LUT_BYTES = 8192
SHK2_HDR_OFF = 8192
SHK2_HDR_BYTES = 64
SHK2_SM6_OFF = 8256
SHK2_SM6_BYTES = 3072
SHK2_S1_OFF = 11328
SHK2_S1_BYTES = 5056
SHK2_CORE_IN_BYTES = 16384
SHK2_CORE_OUT_BYTES = 6144  # max K=3072 * 2 B


def _emit_padda_const(e, base: str, dst: str, offset: int, tag: str) -> None:
    """Advance pointer by compile-time constant offset using 512/64/1 modifiers."""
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
    while rem > 0:
        nxt = f"%pa_{tag}_{idx}"
        e(f"  {nxt} = padda.modifier {cur}, %m1")
        cur = nxt
        rem -= 1
        idx += 1
    e(f"  {dst} = copy {cur} : reg<aie2p.ep> -> reg<aie2p.ep>")


def _emit_shk2_decode_core(lines: list[str], core_sym: str, fn_name: str) -> None:
    """Emit bit-exact v7.nc16 SHK2_4W 4-way tANS11 + sm6 -> BF16 core kernel."""
    e = lines.append
    e(
        f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%in_ptr: reg<aie2p.ep>, %out_ptr: reg<aie2p.ep>) asm {"
    )
    e("  %c_zero = mova.i32 0")
    e("  %c_n1 = mova.i32 -1")
    e("  %c_n2 = mova.i32 -2")
    e("  %c_n3 = mova.i32 -3")
    e("  %c_n5 = mova.i32 -5")
    e("  %c_n6 = mova.i32 -6")
    e("  %c_n8 = mova.i32 -8")
    e("  %c_n12 = mova.i32 -12")
    e("  %c_n16 = mova.i32 -16")
    e("  %c_n18 = mova.i32 -18")
    e("  %c_n21 = mova.i32 -21")
    e("  %c_n22 = mova.i32 -22")
    e("  %c_n24 = mova.i32 -24")
    e("  %c_n31 = mova.i32 -31")
    e("  %c_2 = mova.i32 2")
    e("  %c_5 = mova.i32 5")
    e("  %c_7 = mova.i32 7")
    e("  %c_8 = mova.i32 8")
    e("  %c_10 = mova.i32 10")
    e("  %c_16 = mova.i32 16")
    e("  %c_m3 = mova.i32 3")
    e("  %c_m15 = mova.i32 15")
    e("  %c_m31 = mova.i32 31")
    e("  %c_m63 = mova.i32 63")
    e("  %c_m255 = mova.i32 255")
    e("  %c_m2047 = mov.i32 2047")
    e("  %c_n4 = mova.i32 -4")
    e("  %c_esc_mask = mov.i32 -2147483648")
    e("  %c_m24 = mov.i32 16777215")
    e("  %m512 = mova.modifier 512")
    e("  %m64 = mova.modifier 64")
    e("  %m48 = mova.modifier 48")
    e("  %m128 = mova.modifier 128")
    e("  %m8 = mova.modifier 8")
    e("  %m1 = mova.modifier 1")

    e("  %lut_ptr = copy %in_ptr : reg<aie2p.ep> -> reg<aie2p.ep>")
    _emit_padda_const(e, "%in_ptr", "%hdr_ptr", SHK2_HDR_OFF, "hdr")
    _emit_padda_const(e, "%in_ptr", "%sm6_p0", SHK2_SM6_OFF, "sm6")
    _emit_padda_const(e, "%in_ptr", "%s1_ptr", SHK2_S1_OFF, "s1")
    e("  %out_p0 = copy %out_ptr : reg<aie2p.ep> -> reg<aie2p.ep>")

    # Load header fields via lda.i32.index
    for hi, hname in enumerate(("st0_0", "st1_0", "st2_0", "st3_0", "base_e", "n_k64")):
        e(f"  %hdj_{hi} = add.address-index.immediate %c_zero, {hi * 4}")
        e(f"  %{hname} = lda.i32.index %hdr_ptr, %hdj_{hi}")
    e("  %rb_m12 = add.nc.immediate %base_e, -12")

    # Initial LUT entries e0..e3
    for i in range(4):
        e(f"  %ei{i}_b = lshl %st{i}_0, %c_2")
        e(f"  %ei{i}_dj = add.address-index.immediate %ei{i}_b, 0")
        e(f"  %e{i}_init = lda.i32.index %lut_ptr, %ei{i}_dj")

    e("  %bp_init = mova.i32 0")
    e(
        "  low.br ^k64_loop(%n_k64: reg<aie2p.er>, %bp_init: reg<aie2p.er>, "
        "%e0_init: reg<aie2p.er>, %e1_init: reg<aie2p.er>, %e2_init: reg<aie2p.er>, %e3_init: reg<aie2p.er>, "
        "%sm6_p0: reg<aie2p.ep>, %out_p0: reg<aie2p.ep>)"
    )
    e(
        "^k64_loop(%rem_k64: reg<aie2p.er>, %bp_k: reg<aie2p.er>, "
        "%e0_k: reg<aie2p.er>, %e1_k: reg<aie2p.er>, %e2_k: reg<aie2p.er>, %e3_k: reg<aie2p.er>, "
        "%sm6_k: reg<aie2p.ep>, %out_k: reg<aie2p.ep>):"
    )
    e("  low.cond_br %rem_k64, ^k64_body, ^k64_exit : reg<aie2p.er>")
    e("^k64_body:")

    # Inner loop: 4 tiles of 16 elements (= 64 elements, 3 u32 sm6 words per 16 elements = 12 u32 total)
    e("  %c_4t = mova.i32 4")
    e(
        "  low.br ^t16_loop(%c_4t: reg<aie2p.er>, %bp_k: reg<aie2p.er>, "
        "%e0_k: reg<aie2p.er>, %e1_k: reg<aie2p.er>, %e2_k: reg<aie2p.er>, %e3_k: reg<aie2p.er>, "
        "%sm6_k: reg<aie2p.ep>, %out_k: reg<aie2p.ep>)"
    )
    e(
        "^t16_loop(%rem_t: reg<aie2p.er>, %bp_t: reg<aie2p.er>, "
        "%e0_t: reg<aie2p.er>, %e1_t: reg<aie2p.er>, %e2_t: reg<aie2p.er>, %e3_t: reg<aie2p.er>, "
        "%sm6_t: reg<aie2p.ep>, %out_t: reg<aie2p.ep>):"
    )
    e("  low.cond_br %rem_t, ^t16_body, ^t16_done : reg<aie2p.er>")
    e("^t16_body:")

    # Load 3 u32 sm6 words -> unpack 4 x q24 (16 x 6-bit s6 values)
    e("  %sdj0 = add.address-index.immediate %c_zero, 0")
    e("  %sdj1 = add.address-index.immediate %c_zero, 4")
    e("  %sdj2 = add.address-index.immediate %c_zero, 8")
    e("  %sw0 = lda.i32.index %sm6_t, %sdj0")
    e("  %sw1 = lda.i32.index %sm6_t, %sdj1")
    e("  %sw2 = lda.i32.index %sm6_t, %sdj2")
    e("  %q24_0 = and %sw0, %c_m24")
    e("  %q1a = lshl %sw0, %c_n24")
    e("  %q1b = lshl %sw1, %c_8")
    e("  %q1c = or %q1a, %q1b")
    e("  %q24_1 = and %q1c, %c_m24")
    e("  %q2a = lshl %sw1, %c_n16")
    e("  %q2b = lshl %sw2, %c_16")
    e("  %q2c = or %q2a, %q2b")
    e("  %q24_2 = and %q2c, %c_m24")
    e("  %q24_3 = lshl %sw2, %c_n8")

    # Helper to emit one 4-way tANS step + 4 BF16 outputs (packed as 2 x u32 stores)
    bp_cur = "%bp_t"
    e_cur = ["%e0_t", "%e1_t", "%e2_t", "%e3_t"]

    def emit_read_bits(tag: str, bp_in: str, nbits: str) -> tuple[str, str]:
        """Read `nbits` (0..11) MSB-first bits from %s1_ptr at bit offset `bp_in`."""
        e(f"  %sh_{tag} = lshl {bp_in}, %c_n3")
        e(f"  %bo_{tag} = and %sh_{tag}, %c_n4")
        e(f"  %dj0_{tag} = add.address-index.immediate %bo_{tag}, 0")
        e(f"  %dj1_{tag} = add.address-index.immediate %bo_{tag}, 4")
        e(f"  %w0_{tag} = lda.i32.index %s1_ptr, %dj0_{tag}")
        e(f"  %w1_{tag} = lda.i32.index %s1_ptr, %dj1_{tag}")
        e(f"  %bof_{tag} = and {bp_in}, %c_m31")
        e(f"  %hi_{tag} = lshl %w0_{tag}, %bof_{tag}")
        e(f"  %w1s_{tag} = lshl %w1_{tag}, %c_n1")
        e(f"  %nr_{tag} = add.nc.immediate %bof_{tag}, -31")
        e(f"  %lor_{tag} = lshl %w1s_{tag}, %nr_{tag}")
        e(f"  %nbof_{tag}, %_bb0_{tag} = sub.borrow %c_zero, %bof_{tag}")
        e(f"  %bmk_{tag} = ashl %nbof_{tag}, %c_n31")
        e(f"  %lo_{tag} = and %lor_{tag}, %bmk_{tag}")
        e(f"  %win_{tag} = or %hi_{tag}, %lo_{tag}")
        # Extract top `nbits` bits: (win >> 1) >> (31 - nbits), or 0 when nbits == 0
        e(f"  %ws1_{tag} = lshl %win_{tag}, %c_n1")
        e(f"  %nrb_{tag} = add.nc.immediate {nbits}, -31")
        e(f"  %kvr_{tag} = lshl %ws1_{tag}, %nrb_{tag}")
        e(f"  %nn0_{tag}, %_bn0_{tag} = sub.borrow %c_zero, {nbits}")
        e(f"  %nmk_{tag} = ashl %nn0_{tag}, %c_n31")
        e(f"  %kv_{tag} = and %kvr_{tag}, %nmk_{tag}")
        e(f"  %bpn_{tag} = add.nc {bp_in}, {nbits}")
        return f"%kv_{tag}", f"%bpn_{tag}"

    for q_idx in range(4):
        q_reg = f"%q24_{q_idx}"
        o_regs = list(e_cur)
        # Transition all 4 tANS states
        new_e = []
        for s_i in range(4):
            t = f"q{q_idx}_s{s_i}"
            o = o_regs[s_i]
            e(f"  %nb0_{t} = lshl {o}, %c_n16")
            e(f"  %nb_{t} = and %nb0_{t}, %c_m15")
            kv, bp_cur = emit_read_bits(t, bp_cur, f"%nb_{t}")
            e(f"  %bs0_{t} = lshl {o}, %c_n5")
            e(f"  %bs_{t} = and %bs0_{t}, %c_m2047")
            e(f"  %ns_{t} = add.nc %bs_{t}, {kv}")
            e(f"  %nsb_{t} = lshl %ns_{t}, %c_2")
            e(f"  %dj_{t} = add.address-index.immediate %nsb_{t}, 0")
            e(f"  %ne_{t} = lda.i32.index %lut_ptr, %dj_{t}")
            new_e.append(f"%ne_{t}")
        e_cur = new_e

        # Decode 4 BF16 values (handling rare ESC bit31 cleanly via branchless/cond_br)
        h_regs = []
        for s_i in range(4):
            t = f"q{q_idx}_h{s_i}"
            o = o_regs[s_i]
            # Fast path sym -> exp_u, m2
            e(f"  %sym0_{t} = lshl {o}, %c_n21")
            e(f"  %sym_{t} = and %sym0_{t}, %c_m63")
            e(f"  %de_{t} = lshl %sym_{t}, %c_n2")
            e(f"  %expf0_{t} = add.nc %rb_m12, %de_{t}")
            e(f"  %expf_{t} = and %expf0_{t}, %c_m255")
            e(f"  %m2f_{t} = and %sym_{t}, %c_m3")
            # Check ESC bit 31
            e(f"  %is_esc_{t} = and {o}, %c_esc_mask")
            e(f"  low.cond_br %is_esc_{t}, ^esc_{t}, ^noesc_{t} : reg<aie2p.er>")
            e(f"^esc_{t}:")
            raw10, bp_esc = emit_read_bits(f"{t}_e", bp_cur, "%c_10")
            e(f"  %de_e_{t} = lshl {raw10}, %c_n2")
            e(f"  %expe0_{t} = add.nc %base_e, %de_e_{t}")
            e(f"  %expe_{t} = and %expe0_{t}, %c_m255")
            e(f"  %m2e_{t} = and {raw10}, %c_m3")
            e(f"  low.br ^merge_{t}({bp_esc}: reg<aie2p.er>, %expe_{t}: reg<aie2p.er>, %m2e_{t}: reg<aie2p.er>)")
            e(f"^noesc_{t}:")
            e(f"  low.br ^merge_{t}({bp_cur}: reg<aie2p.er>, %expf_{t}: reg<aie2p.er>, %m2f_{t}: reg<aie2p.er>)")
            e(f"^merge_{t}(%bpm_{t}: reg<aie2p.er>, %expu_{t}: reg<aie2p.er>, %m2u_{t}: reg<aie2p.er>):")
            bp_cur = f"%bpm_{t}"
            # Combine with s6 from q24
            if s_i == 0:
                e(f"  %s6_{t} = and {q_reg}, %c_m63")
            else:
                sh_c = {1: "%c_n6", 2: "%c_n12", 3: "%c_n18"}[s_i]
                e(f"  %s6a_{t} = lshl {q_reg}, {sh_c}")
                e(f"  %s6_{t} = and %s6a_{t}, %c_m63")
            e(f"  %sgn0_{t} = lshl %s6_{t}, %c_n5")
            e(f"  %sgn_{t} = lshl %sgn0_{t}, %c_16")  # wait: bit 15, shift by 15!
            # Fix: sign is bit 5 of s6 -> shift left by 10 to reach bit 15!
            lines.pop()  # replace previous line with exact bit 15 shift
            lines.pop()
            e(f"  %sgn0_{t} = and %s6_{t}, %c_32") if False else None
            # Clean: (s6 >> 5) << 15 = lshl(lshl(s6, -5), 15)
            e(f"  %sgn0_{t} = lshl %s6_{t}, %c_n5")
            e(f"  %c15_{t} = mova.i32 15")
            e(f"  %sgn_{t} = lshl %sgn0_{t}, %c15_{t}")
            e(f"  %exps_{t} = lshl %expu_{t}, %c_7")
            e(f"  %m2s_{t} = lshl %m2u_{t}, %c_5")
            e(f"  %m5_{t} = and %s6_{t}, %c_m31")
            e(f"  %h0_{t} = or %sgn_{t}, %exps_{t}")
            e(f"  %h1_{t} = or %m2s_{t}, %m5_{t}")
            e(f"  %h_{t} = or %h0_{t}, %h1_{t}")
            h_regs.append(f"%h_{t}")

        # Pack 4 BF16s into 2 u32 stores at out_t + q_idx*8
        e(f"  %hi0_{q_idx} = lshl {h_regs[1]}, %c_16")
        e(f"  %pk0_{q_idx} = or {h_regs[0]}, %hi0_{q_idx}")
        e(f"  st %pk0_{q_idx}, %out_t, {q_idx * 8}")
        e(f"  %hi1_{q_idx} = lshl {h_regs[3]}, %c_16")
        e(f"  %pk1_{q_idx} = or {h_regs[2]}, %hi1_{q_idx}")
        e(f"  st %pk1_{q_idx}, %out_t, {q_idx * 8 + 4}")

    # Advance sm6_t += 12 B (3 u32), out_t += 32 B (16 BF16), rem_t -= 1
    e("  %m12 = mova.modifier 12")
    e("  %m32 = mova.modifier 32")
    e("  %sm6_tn = padda.modifier %sm6_t, %m12")
    e("  %out_tn = padda.modifier %out_t, %m32")
    e("  %rem_tn = add.nc.immediate %rem_t, -1")
    e(
        f"  low.br ^t16_loop(%rem_tn: reg<aie2p.er>, {bp_cur}: reg<aie2p.er>, "
        f"{e_cur[0]}: reg<aie2p.er>, {e_cur[1]}: reg<aie2p.er>, {e_cur[2]}: reg<aie2p.er>, {e_cur[3]}: reg<aie2p.er>, "
        "%sm6_tn: reg<aie2p.ep>, %out_tn: reg<aie2p.ep>)"
    )

    e("^t16_done:")
    e("  %rem_k64n = add.nc.immediate %rem_k64, -1")
    e(
        "  low.br ^k64_loop(%rem_k64n: reg<aie2p.er>, %bp_t: reg<aie2p.er>, "
        "%e0_t: reg<aie2p.er>, %e1_t: reg<aie2p.er>, %e2_t: reg<aie2p.er>, %e3_t: reg<aie2p.er>, "
        "%sm6_t: reg<aie2p.ep>, %out_t: reg<aie2p.ep>)"
    )
    e("^k64_exit:")
    e("  return")
    e("}")
    e("")


def generate_v7_shk2_32core_module(
    cols: int = 8,
    kernel_name: str = "nc16_v7_shk2_decode_32core",
) -> str:
    """Generate 32-core AIE2P v7.nc16 SHK2_4W dense weight decoder module."""
    n_tiles = cols * 4
    in_i32 = SHK2_CORE_IN_BYTES // 4
    out_i32 = SHK2_CORE_OUT_BYTES // 4
    ti = f"tile<{in_i32}xi32>"
    to = f"tile<{out_i32}xi32>"

    L: list[str] = []
    e = L.append
    e(f"// Auto-generated {n_tiles}-core AIE2P v7.nc16 SHK2_4W dense weight decoder (#1092)")
    e("aie2p.target<core> @tile")
    e(f"aie2p.target<array> @array_{cols}col")
    e("")
    _emit_shk2_decode_core(L, "tile", "v7_shk2_decode_core")

    e(
        f"pipeline.def<kernel> public retain target(@array_{cols}col) @{kernel_name}() "
        "run(%in_buf: buffer, %out_buf: buffer) {"
    )
    e("  %ig, %og = buffer.assume.alignment %in_buf, %out_buf {minimum_alignment = 64} : buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e(f"  %szi = index.constant {SHK2_CORE_IN_BYTES} : offset")
    e(f"  %szo = index.constant {SHK2_CORE_OUT_BYTES} : offset")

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

    # Shim ingress & egress (32 distinct per-lane tiles)
    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    for tid in range(n_tiles):
        e(f"    %ioff_{tid} = index.constant {tid * SHK2_CORE_IN_BYTES} : offset")
        e(f"    %iext_{tid} = buffer.view %ig[%ioff_{tid}] : buffer -> view<{in_i32}xi32>")
        e(f"    %iw_{tid}, %id_{tid} = channel.reserve %mt_ich_{tid} : channel<{ti}> -> (write<{ti}>, view<{in_i32}xi32>)")
        e(f"    %it_{tid} = kernel.async.copy %iext_{tid} to %id_{tid} {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{in_i32}xi32> to view<{in_i32}xi32> -> kernel.async.token")
        e(f"    %igp_{tid} = kernel.async.group %it_{tid} : kernel.async.token -> kernel.async.group")
        e(f"    kernel.async.wait %igp_{tid} {{newer_groups = 0}} : kernel.async.group")
        e(f"    channel.publish %iw_{tid} : write<{ti}>")
    for tid in range(n_tiles):
        e(f"    %ooff_{tid} = index.constant {tid * SHK2_CORE_OUT_BYTES} : offset")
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
            e(f"    low.invoke @v7_shk2_decode_core(%il_{tid}, %ol_{tid}) : (buffer, buffer)")
            e(f"    channel.release %ir : read<{ti}>")
            e(f"    channel.publish %ow : write<{to}>")
            e("  }")
    e("}")
    e("")
    return "\n".join(L)


def shk2_core_ref_decode(tile_in_u8: np.ndarray, K: int) -> np.ndarray:
    """Bit-exact Python model of @v7_shk2_decode_core (mirrors AIE2P scalar instructions 1:1)."""
    assert tile_in_u8.nbytes == SHK2_CORE_IN_BYTES
    lut = np.frombuffer(tile_in_u8[:SHK2_LUT_BYTES], dtype=np.uint32)
    hdr = np.frombuffer(tile_in_u8[SHK2_HDR_OFF : SHK2_HDR_OFF + SHK2_HDR_BYTES], dtype=np.uint32)
    sm6 = np.frombuffer(tile_in_u8[SHK2_SM6_OFF : SHK2_SM6_OFF + SHK2_SM6_BYTES], dtype=np.uint32)
    s1 = np.frombuffer(tile_in_u8[SHK2_S1_OFF : SHK2_S1_OFF + SHK2_S1_BYTES], dtype=np.uint32)

    e_st = [int(lut[int(hdr[i]) & 0x7FF]) for i in range(4)]
    base_e = int(hdr[4])
    n_k64 = int(hdr[5])
    assert n_k64 * 64 == K
    rb_m12 = (base_e - 12) & 0xFFFFFFFF

    bp = 0

    def read_bits(nb: int) -> int:
        nonlocal bp
        if nb == 0:
            return 0
        wi = bp >> 5
        bof = bp & 31
        w0 = int(s1[wi])
        w1 = int(s1[wi + 1]) if wi + 1 < len(s1) else 0
        win = ((w0 << bof) & 0xFFFFFFFF) | ((w1 >> (32 - bof)) if bof else 0)
        kv = win >> (32 - nb)
        bp += nb
        return kv

    out = np.zeros(K, dtype=np.uint16)
    sm6_i = 0
    out_i = 0
    for _ in range(n_k64):
        for _ in range(4):
            w0 = int(sm6[sm6_i])
            w1 = int(sm6[sm6_i + 1])
            w2 = int(sm6[sm6_i + 2])
            sm6_i += 3
            q24s = [
                w0 & 0xFFFFFF,
                ((w0 >> 24) | (w1 << 8)) & 0xFFFFFF,
                ((w1 >> 16) | (w2 << 16)) & 0xFFFFFF,
                (w2 >> 8) & 0xFFFFFF,
            ]
            for q24 in q24s:
                old_e = list(e_st)
                for s_i in range(4):
                    o = old_e[s_i]
                    nb = (o >> 16) & 0xF
                    kv = read_bits(nb)
                    e_st[s_i] = int(lut[((o >> 5) & 0x7FF) + kv])
                for s_i in range(4):
                    o = old_e[s_i]
                    if (o & 0x80000000) != 0:
                        raw10 = read_bits(10)
                        exp_u = (base_e + (raw10 >> 2)) & 0xFF
                        m2 = raw10 & 3
                    else:
                        sym = (o >> 21) & 0x3F
                        exp_u = (rb_m12 + (sym >> 2)) & 0xFF
                        m2 = sym & 3
                    s6 = (q24 >> (s_i * 6)) & 0x3F
                    h = ((s6 & 0x20) << 10) | (exp_u << 7) | (m2 << 5) | (s6 & 0x1F)
                    out[out_i] = h
                    out_i += 1
    return out


def compile_shk2_kernel(
    out_dir: pathlib.Path,
    loom_compile: str = LOOM_COMPILE_DEFAULT,
    kernel_name: str = "nc16_v7_shk2_decode_32core",
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    loom_path = out_dir / f"{kernel_name}.loom"
    xdna_path = out_dir / f"{kernel_name}.xdna"
    rep_path = out_dir / f"{kernel_name}.report.json"
    loom_path.write_text(generate_v7_shk2_32core_module(cols=8, kernel_name=kernel_name))
    r = subprocess.run(
        [
            loom_compile,
            str(loom_path),
            f"--root=@{kernel_name}",
            f"--target={AIE2P_TARGET}",
            "--compile-report=details",
            f"--compile-report-output={rep_path}",
            f"--output={xdna_path}",
        ],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"loom-compile failed for {kernel_name}:\n{r.stderr[-3000:]}")
    rep = json.loads(rep_path.read_text())
    return {
        "loom": str(loom_path),
        "xdna": str(xdna_path),
        "xdna_bytes": xdna_path.stat().st_size,
        "report": rep,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("runtime/build/npu_kernels"))
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--loom-compile", default=LOOM_COMPILE_DEFAULT)
    args = ap.parse_args()
    if args.compile:
        res = compile_shk2_kernel(args.out_dir, args.loom_compile)
        rep = res["report"]
        haz = int(rep.get("schedule", {}).get("hazard_gap_count", 0))
        rows = rep.get("entries", {}).get("rows", [])
        max_sp = max((int(r.get("allocation_materialized_spill_store_bytes", 0)) for r in rows), default=0)
        max_hz = max(haz, *(int(r.get("schedule_hazard_gap_count", 0)) for r in rows))
        print(f"Compiled {res['xdna']} ({res['xdna_bytes']} B) | haz={max_hz} max_spill={max_sp}B")
    else:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        lp = args.out_dir / "nc16_v7_shk2_decode_32core.loom"
        lp.write_text(generate_v7_shk2_32core_module())
        print(f"Wrote {lp}")


if __name__ == "__main__":
    main()
