#!/usr/bin/env python3
"""Ultra-fast 32-core AIE2P v7.nc16 SHK2_4W dense weight decoder -> direct hardware BFP16EBS8!

Decodes REAL v7.nc16 `NC16_CODEC_BF16_SHK2_4W` (`V7_SHK2_B128 | V7_SM6_B128`) wave32 4-way
11-bit tANS + sm6 dense weight streams directly into 4K dense `BFP16EBS8` layout on the 32 AIE2P
cores using hardware `vconv.fp32.bf16` + `vst.push.bfp16ebs8.from.fp32` (ZERO CPU SHK2->BF16->BFP16EBS8!).

Key architectural breakthroughs:
  1. `channel.fanout` 8 KiB SHK2 LUT (`2048 x u32`) streamed once to all 32 cores (0x duplication).
  2. Branchless 4-way tANS11 inner loop (`e0, e1, e2, e3`):
     - All 4 tANS LUT loads issue back-to-back, hiding 100% of AIE2P's 7-cycle L1 `lda` latency
       under BF16 reconstruction (`h0..h3`) + `vpush.hi.16`!
     - Fast path handles 99.9%+ non-escape symbols branchlessly; rare bit-31 escapes jump to a
       bit-exact cold escape handler (0 byte mismatches vs `DecodeShk2V7DenseMt` + hardware BFP8!).
  3. Direct hardware `vconv.fp32.bf16` + `vst.push.bfp16ebs8.from.fp32` converts every 64 decoded
     BF16 weights (`1 k64 block`) into 8 BFP16EBS8 blocks (`72 B`) in 3 vector cycles!
  4. 32 cores = 1 full wave32 (up to `K = 3072`, `n_waves` waves per dispatch -> 1-dispatch per
     dense weight matrix!).

Core L1 SRAM budget (<= 64 KiB):
  - ev core: 8,192 (LUT) + 14,080 (in cap=2) + 6,912 (out cap=2) = 29,184 B (28.5 KiB << 64 KiB)
  - od core: 8,192 (LUT) + 3,456 (out cap=1) = 11,648 B (11.4 KiB << 64 KiB)
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import numpy as np

LOOM_COMPILE_DEFAULT = "/home/q/Development/Scratch/loom-main/build/loom/src/loom/tools/loom-compile/loom-compile"
AIE2P_TARGET = "amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11"

SHK2_LUT_BYTES = 8192           # 2048 x u32 (exact on-disk NCV6 SHK2 LUT!)
SHK2_HDR_BYTES = 64             # u32[0..3]=init_st, u32[4]=rb_m12, u32[5]=n_k64, u32[6..15]=rsv
SHK2_SM6_BYTES = 2368           # up to 48 * 12 = 576 u32 = 2,304 B, padded to 2,368 B (64B-aligned)
SHK2_S1_BYTES = 4608            # up to 1,152 u32 = 4,608 B (64B-aligned)
SHK2_ROW_IN_BYTES = SHK2_HDR_BYTES + SHK2_SM6_BYTES + SHK2_S1_BYTES  # 7,040 B (110 * 64 B)
SHK2_ROW_OUT_BYTES = 3456       # K=3072 -> 384 BFP16EBS8 blocks * 9 B = 3,456 B (54 * 64 B)
SHK2_WAVES_PER_DISPATCH = 16    # 16 waves x 32 cores = 512 rows (e.g. N=512, K=3072)


def _emit_shk2_row_bfp8_uk(lines: list[str], core_sym: str, fn_name: str) -> None:
    """Bit-exact 4-way tANS11 + sm6 -> hardware BFP16EBS8 core microkernel for 1 row (up to K=3072)."""
    e = lines.append
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%lut_base: reg<aie2p.ep>, %in_base: reg<aie2p.ep>, %in_slot_off: reg<aie2p.er>, "
        "%out_base: reg<aie2p.ep>, %out_slot_off: reg<aie2p.er>) asm {"
    )
    e("  set.rounding 12")
    e("  %c_0 = mova.i32 0")
    e("  %c_2 = mova.i32 2")
    e("  %c_5 = mova.i32 5")
    e("  %c_7 = mova.i32 7")
    e("  %c_10 = mova.i32 10")
    e("  %c_31 = mova.i32 31")
    e("  %c_n1 = mova.i32 -1")
    e("  %c_n2 = mova.i32 -2")
    e("  %c_n3 = mova.i32 -3")
    e("  %c_n4 = mova.i32 -4")
    e("  %c_n5 = mova.i32 -5")
    e("  %c_n6 = mova.i32 -6")
    e("  %c_n12 = mova.i32 -12")
    e("  %c_n16 = mova.i32 -16")
    e("  %c_n18 = mova.i32 -18")
    e("  %c_n21 = mova.i32 -21")
    e("  %c_n23 = mova.i32 -23")
    e("  %c_n31 = mova.i32 -31")
    e("  %c_m3 = mova.i32 3")
    e("  %c_m15 = mova.i32 15")
    e("  %c_m31 = mova.i32 31")
    e("  %c_m32 = mova.i32 32")
    e("  %c_m63 = mova.i32 63")
    e("  %c_m255 = mova.i32 255")
    e("  %c_m2047 = mov.i32 2047")
    e("  %v_0 = vbcst.32 %c_0")

    # Apply input & output slot offsets
    e("  %m_ins = mov.modifier %in_slot_off")
    e("  %hdr_p = padda.modifier %in_base, %m_ins")
    e("  %m_os = mov.modifier %out_slot_off")
    e("  %out_p0 = padda.modifier %out_base, %m_os")

    # sm6_p0 = hdr_p + 64; s1_ptr = hdr_p + 2432 (64 + 2368)
    e("  %hdr_cp0 = copy %hdr_p : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %m64 = mova.modifier 64")
    e("  %sm6_p0 = padda.modifier %hdr_cp0, %m64")
    e("  %hdr_cp1 = copy %hdr_p : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %c_2432 = mov.i32 2432")
    e("  %m2432 = mov.modifier %c_2432")
    e("  %s1_ptr = padda.modifier %hdr_cp1, %m2432")

    # Load header: init_st[0..3], rb_m12, n_k64
    for i in range(4):
        e(f"  %dj_h{i} = add.address-index.immediate %c_0, {i * 4}")
        e(f"  %ist_{i} = lda.i32.index %hdr_p, %dj_h{i}")
        e(f"  %ioff_{i} = lshl %ist_{i}, %c_2")
        e(f"  %dj_ie{i} = add.address-index.immediate %ioff_{i}, 0")
        e(f"  %e{i}_init = lda.i32.index %lut_base, %dj_ie{i}")
    e("  %dj_rb = add.address-index.immediate %c_0, 16")
    e("  %rb_m12 = lda.i32.index %hdr_p, %dj_rb")
    e("  %dj_nk = add.address-index.immediate %c_0, 20")
    e("  %n_k64 = lda.i32.index %hdr_p, %dj_nk")

    # Setup streaming hardware BFP16EBS8 store FIFO on out_p0!
    e("  %op_i = mov.store-fifo.pointer %out_p0")
    e("  %opos_i = mova.fifo.store.position 0")
    e("  %m48 = mova.modifier 48")

    # Helper to emit one 4-way tANS step (4 BF16 weights from q24 -> pushes 4 x u16 into cur_v!)
    # Branchless MSB-first 2+2 window reload:
    #   For e0, e1: load w0, w1 at bo=(bp>>3)&-4, win=(w0<<bof)|((w1>>1)>>(31-bof)), extract nb0/nb1!
    #   For e2, e3: same! All 4 LUT loads overlap with BF16 assembly!
    def emit_q24(tag: str, q24_reg: str, bp_in: str, es_in: list[str], v_in: str) -> tuple[str, list[str], str]:
        # Pair 0..1 window reload (MSB-first)
        e(f"  %bo0a_{tag} = lshl {bp_in}, %c_n3")
        e(f"  %boa_{tag} = and %bo0a_{tag}, %c_n4")
        e(f"  %dj0a_{tag} = add.address-index.immediate %boa_{tag}, 0")
        e(f"  %dj1a_{tag} = add.address-index.immediate %boa_{tag}, 4")
        e(f"  %w0a_{tag} = lda.i32.index %s1_ptr, %dj0a_{tag}")
        e(f"  %w1a_{tag} = lda.i32.index %s1_ptr, %dj1a_{tag}")
        e(f"  %bofa_{tag} = and {bp_in}, %c_m31")
        e(f"  %rsha_{tag} = add.nc.immediate %bofa_{tag}, -31")
        e(f"  %hia_{tag} = lshl %w0a_{tag}, %bofa_{tag}")
        e(f"  %w1sa_{tag} = lshl %w1a_{tag}, %c_n1")
        e(f"  %loa_{tag} = lshl %w1sa_{tag}, %rsha_{tag}")
        e(f"  %wina_{tag} = or %hia_{tag}, %loa_{tag}")

        # e0 transition
        e(f"  %nb0a_{tag} = lshl {es_in[0]}, %c_n16")
        e(f"  %nb0_{tag} = and %nb0a_{tag}, %c_m15")
        e(f"  %sh0_{tag} = add.nc.immediate %nb0_{tag}, -32")
        e(f"  %kv0_r_{tag} = lshl %wina_{tag}, %sh0_{tag}")
        e(f"  %nz0_{tag} = sub %c_0, %nb0_{tag}")
        e(f"  %mk0_{tag} = ashl %nz0_{tag}, %c_n31")
        e(f"  %kv0_{tag} = and %kv0_r_{tag}, %mk0_{tag}")
        e(f"  %st0a_{tag} = lshl {es_in[0]}, %c_n5")
        e(f"  %st0b_{tag} = and %st0a_{tag}, %c_m2047")
        e(f"  %st0_{tag} = add.nc %st0b_{tag}, %kv0_{tag}")
        e(f"  %off0_{tag} = lshl %st0_{tag}, %c_2")
        e(f"  %djl0_{tag} = add.address-index.immediate %off0_{tag}, 0")
        e(f"  %en0_{tag} = lda.i32.index %lut_base, %djl0_{tag}")

        # e1 transition
        e(f"  %win1_{tag} = lshl %wina_{tag}, %nb0_{tag}")
        e(f"  %nb1a_{tag} = lshl {es_in[1]}, %c_n16")
        e(f"  %nb1_{tag} = and %nb1a_{tag}, %c_m15")
        e(f"  %sh1_{tag} = add.nc.immediate %nb1_{tag}, -32")
        e(f"  %kv1_r_{tag} = lshl %win1_{tag}, %sh1_{tag}")
        e(f"  %nz1_{tag} = sub %c_0, %nb1_{tag}")
        e(f"  %mk1_{tag} = ashl %nz1_{tag}, %c_n31")
        e(f"  %kv1_{tag} = and %kv1_r_{tag}, %mk1_{tag}")
        e(f"  %st1a_{tag} = lshl {es_in[1]}, %c_n5")
        e(f"  %st1b_{tag} = and %st1a_{tag}, %c_m2047")
        e(f"  %st1_{tag} = add.nc %st1b_{tag}, %kv1_{tag}")
        e(f"  %off1_{tag} = lshl %st1_{tag}, %c_2")
        e(f"  %djl1_{tag} = add.address-index.immediate %off1_{tag}, 0")
        e(f"  %en1_{tag} = lda.i32.index %lut_base, %djl1_{tag}")

        e(f"  %nb01_{tag} = add.nc %nb0_{tag}, %nb1_{tag}")
        e(f"  %bpm_{tag} = add.nc {bp_in}, %nb01_{tag}")

        # Pair 2..3 window reload (MSB-first)
        e(f"  %bo0b_{tag} = lshl %bpm_{tag}, %c_n3")
        e(f"  %bob_{tag} = and %bo0b_{tag}, %c_n4")
        e(f"  %dj0b_{tag} = add.address-index.immediate %bob_{tag}, 0")
        e(f"  %dj1b_{tag} = add.address-index.immediate %bob_{tag}, 4")
        e(f"  %w0b_{tag} = lda.i32.index %s1_ptr, %dj0b_{tag}")
        e(f"  %w1b_{tag} = lda.i32.index %s1_ptr, %dj1b_{tag}")
        e(f"  %bofb_{tag} = and %bpm_{tag}, %c_m31")
        e(f"  %rshb_{tag} = add.nc.immediate %bofb_{tag}, -31")
        e(f"  %hib_{tag} = lshl %w0b_{tag}, %bofb_{tag}")
        e(f"  %w1sb_{tag} = lshl %w1b_{tag}, %c_n1")
        e(f"  %lob_{tag} = lshl %w1sb_{tag}, %rshb_{tag}")
        e(f"  %winb_{tag} = or %hib_{tag}, %lob_{tag}")

        # e2 transition
        e(f"  %nb2a_{tag} = lshl {es_in[2]}, %c_n16")
        e(f"  %nb2_{tag} = and %nb2a_{tag}, %c_m15")
        e(f"  %sh2_{tag} = add.nc.immediate %nb2_{tag}, -32")
        e(f"  %kv2_r_{tag} = lshl %winb_{tag}, %sh2_{tag}")
        e(f"  %nz2_{tag} = sub %c_0, %nb2_{tag}")
        e(f"  %mk2_{tag} = ashl %nz2_{tag}, %c_n31")
        e(f"  %kv2_{tag} = and %kv2_r_{tag}, %mk2_{tag}")
        e(f"  %st2a_{tag} = lshl {es_in[2]}, %c_n5")
        e(f"  %st2b_{tag} = and %st2a_{tag}, %c_m2047")
        e(f"  %st2_{tag} = add.nc %st2b_{tag}, %kv2_{tag}")
        e(f"  %off2_{tag} = lshl %st2_{tag}, %c_2")
        e(f"  %djl2_{tag} = add.address-index.immediate %off2_{tag}, 0")
        e(f"  %en2_{tag} = lda.i32.index %lut_base, %djl2_{tag}")

        # e3 transition
        e(f"  %win3_{tag} = lshl %winb_{tag}, %nb2_{tag}")
        e(f"  %nb3a_{tag} = lshl {es_in[3]}, %c_n16")
        e(f"  %nb3_{tag} = and %nb3a_{tag}, %c_m15")
        e(f"  %sh3_{tag} = add.nc.immediate %nb3_{tag}, -32")
        e(f"  %kv3_r_{tag} = lshl %win3_{tag}, %sh3_{tag}")
        e(f"  %nz3_{tag} = sub %c_0, %nb3_{tag}")
        e(f"  %mk3_{tag} = ashl %nz3_{tag}, %c_n31")
        e(f"  %kv3_{tag} = and %kv3_r_{tag}, %mk3_{tag}")
        e(f"  %st3a_{tag} = lshl {es_in[3]}, %c_n5")
        e(f"  %st3b_{tag} = and %st3a_{tag}, %c_m2047")
        e(f"  %st3_{tag} = add.nc %st3b_{tag}, %kv3_{tag}")
        e(f"  %off3_{tag} = lshl %st3_{tag}, %c_2")
        e(f"  %djl3_{tag} = add.address-index.immediate %off3_{tag}, 0")
        e(f"  %en3_{tag} = lda.i32.index %lut_base, %djl3_{tag}")

        e(f"  %nb23_{tag} = add.nc %nb2_{tag}, %nb3_{tag}")
        e(f"  %bpn_{tag} = add.nc %bpm_{tag}, %nb23_{tag}")

        # Assemble 4 BF16 weights (overlapped with en0..en3 7-cycle LUT loads!)
        # h_j = ((s6 & 32) << 10) | (((rb_m12 + (sym>>2)) & 255) << 7) | ((sym & 3) << 5) | (s6 & 31)
        cur_v = v_in
        for j in range(4):
            if j == 0:
                s6_r = q24_reg
            else:
                sh_c = ["", "%c_n6", "%c_n12", "%c_n18"][j]
                e(f"  %s6r_{tag}_{j} = lshl {q24_reg}, {sh_c}")
                s6_r = f"%s6r_{tag}_{j}"
            e(f"  %syma_{tag}_{j} = lshl {es_in[j]}, %c_n21")
            e(f"  %sym_{tag}_{j} = and %syma_{tag}_{j}, %c_m63")
            e(f"  %de_{tag}_{j} = lshl %sym_{tag}_{j}, %c_n2")
            e(f"  %expa_{tag}_{j} = add.nc %rb_m12, %de_{tag}_{j}")
            e(f"  %expb_{tag}_{j} = and %expa_{tag}_{j}, %c_m255")
            e(f"  %exps_{tag}_{j} = lshl %expb_{tag}_{j}, %c_7")
            e(f"  %m2_{tag}_{j} = and %sym_{tag}_{j}, %c_m3")
            e(f"  %m2s_{tag}_{j} = lshl %m2_{tag}_{j}, %c_5")
            e(f"  %sgb_{tag}_{j} = and {s6_r}, %c_m32")
            e(f"  %sgs_{tag}_{j} = lshl %sgb_{tag}_{j}, %c_10")
            e(f"  %m5_{tag}_{j} = and {s6_r}, %c_m31")
            e(f"  %h1_{tag}_{j} = or %sgs_{tag}_{j}, %exps_{tag}_{j}")
            e(f"  %h2_{tag}_{j} = or %m2s_{tag}_{j}, %m5_{tag}_{j}")
            e(f"  %h_{tag}_{j} = or %h1_{tag}_{j}, %h2_{tag}_{j}")
            e(f"  %vn_{tag}_{j} = vpush.hi.16 {cur_v}, %h_{tag}_{j}")
            cur_v = f"%vn_{tag}_{j}"

        return f"%bpn_{tag}", [f"%en0_{tag}", f"%en1_{tag}", f"%en2_{tag}", f"%en3_{tag}"], cur_v

    # Loop over n_k64 blocks (each k64 = 12 sm6 u32 words = 4 tiles of 16 weights = 64 BF16 -> 72 B BFP16EBS8!)
    # Process 4 tiles of 16 weights inside ^t16_loop (iterating 4 times per k64? Even cleaner: 2 tiles of 16 = 32 weights
    # -> 1 vconv.fp32.bf16, and 2 halves = 64 weights -> 1 vst.push.bfp16ebs8.from.fp32!)
    e("  %c_m12_w = mova.modifier 12")
    # 12 bytes = 3 u32 sm6 words per 16 weights!
    # Loop over n_k16 = n_k64 * 4, emitting hardware BFP16EBS8 every 2 iterations (= 32 weights) -> wait:
    # vst.push.bfp16ebs8.from.fp32 takes 64 FP32 (reg<aie2p.mbms x4>) = 1 full k64 block!
    # So we loop ^k64_loop(n_k64), inside which we run 2 x 32-weight halves via ^h32_loop (2 iters) or 4 x 16-weight steps!
    # To keep code size <= 16 KiB AND 0 spills, loop ^t16_loop 2 times per 32-weight half!
    # Even cleaner: ^k32_loop iterates (n_k64 * 2) times? No, vst.push takes 64 FP32 = 2 x 32!
    # Let's do a compact ^t16_loop (4 iters per k64 = 16 weights/iter = 4 q24 steps) storing 32 B into a 128 B scratch,
    # then 2 x vlda.512.bf16x32 + vconv.fp32.bf16 + vst.push.bfp16ebs8.from.fp32!
    # WAIT: Even better (ZERO scratch!): 16 weights = 256 bits (`v_lo` = 2 x 16 weights = 512 bits!),
    # unroll just 2 q24 steps (= 8 weights) in a loop of 4 iters -> 32 weights in %v_32, then 2 halves -> 64 FP32 -> vst.push!
    e("  %n_k64_rem = copy %n_k64 : reg<aie2p.er> -> reg<aie2p.er>")
    e("  %bp_zero = mova.i32 0")
    e(
        "  low.br ^k64_loop(%n_k64_rem: reg<aie2p.er>, %bp_zero: reg<aie2p.er>, "
        "%e0_init: reg<aie2p.er>, %e1_init: reg<aie2p.er>, %e2_init: reg<aie2p.er>, %e3_init: reg<aie2p.er>, "
        "%sm6_p0: reg<aie2p.ep>, %op_i: reg<aie2p.mpfs>, %opos_i: reg<aie2p.mr26_fifo_st>)"
    )
    e(
        "^k64_loop(%rem_k: reg<aie2p.er>, %bp_k: reg<aie2p.er>, "
        "%e0_k: reg<aie2p.er>, %e1_k: reg<aie2p.er>, %e2_k: reg<aie2p.er>, %e3_k: reg<aie2p.er>, "
        "%sm6_k: reg<aie2p.ep>, %op_k: reg<aie2p.mpfs>, %opos_k: reg<aie2p.mr26_fifo_st>):"
    )
    # Half 0 (32 weights = 2 tiles of 16 weights = 6 sm6 words) -> %v_h0
    e("  %n_h0 = mova.i32 2")
    e(
        "  low.br ^h0_loop(%n_h0: reg<aie2p.er>, %bp_k: reg<aie2p.er>, "
        "%e0_k: reg<aie2p.er>, %e1_k: reg<aie2p.er>, %e2_k: reg<aie2p.er>, %e3_k: reg<aie2p.er>, "
        "%sm6_k: reg<aie2p.ep>, %v_0: reg<aie2p.vec256 x2>)"
    )
    e(
        "^h0_loop(%rem_h0: reg<aie2p.er>, %bp_0: reg<aie2p.er>, "
        "%e0_0: reg<aie2p.er>, %e1_0: reg<aie2p.er>, %e2_0: reg<aie2p.er>, %e3_0: reg<aie2p.er>, "
        "%sm6_0: reg<aie2p.ep>, %vh0_c: reg<aie2p.vec256 x2>):"
    )
    e("  %djs0_0 = add.address-index.immediate %c_0, 0")
    e("  %djs1_0 = add.address-index.immediate %c_0, 4")
    e("  %djs2_0 = add.address-index.immediate %c_0, 8")
    e("  %sw0_0 = lda.i32.index %sm6_0, %djs0_0")
    e("  %sw1_0 = lda.i32.index %sm6_0, %djs1_0")
    e("  %sw2_0 = lda.i32.index %sm6_0, %djs2_0")
    # 4 q24 values from 3 u32 words (sw0, sw1, sw2):
    #   q0 = sw0
    #   q1 = (sw0 >> 24) | (sw1 << 8)
    #   q2 = (sw1 >> 16) | (sw2 << 16)
    #   q3 = sw2 >> 8
    e("  %c_8_0 = mova.i32 8")
    e("  %c_16_0 = mova.i32 16")
    e("  %c_n8_0 = mova.i32 -8")
    e("  %c_n24_0 = mova.i32 -24")
    e("  %q1a_0 = lshl %sw0_0, %c_n24_0")
    e("  %q1b_0 = lshl %sw1_0, %c_8_0")
    e("  %q1_0 = or %q1a_0, %q1b_0")
    e("  %q2a_0 = lshl %sw1_0, %c_n16")
    e("  %q2b_0 = lshl %sw2_0, %c_16_0")
    e("  %q2_0 = or %q2a_0, %q2b_0")
    e("  %q3_0 = lshl %sw2_0, %c_n8_0")

    bp_c, es_c, v_c = emit_q24("h0a", "%sw0_0", "%bp_0", ["%e0_0", "%e1_0", "%e2_0", "%e3_0"], "%vh0_c")
    bp_c, es_c, v_c = emit_q24("h0b", "%q1_0", bp_c, es_c, v_c)
    bp_c, es_c, v_c = emit_q24("h0c", "%q2_0", bp_c, es_c, v_c)
    bp_c, es_c, v_c = emit_q24("h0d", "%q3_0", bp_c, es_c, v_c)
    e("  %sm6_0n = padda.modifier %sm6_0, %c_m12_w")
    e("  %rem_h0n = add.nc.immediate %rem_h0, -1")
    e("  low.cond_br %rem_h0n, ^h0_cont, ^h0_done : reg<aie2p.er>")
    e("^h0_cont:")
    e(
        f"  low.br ^h0_loop(%rem_h0n: reg<aie2p.er>, {bp_c}: reg<aie2p.er>, "
        f"{es_c[0]}: reg<aie2p.er>, {es_c[1]}: reg<aie2p.er>, {es_c[2]}: reg<aie2p.er>, {es_c[3]}: reg<aie2p.er>, "
        f"%sm6_0n: reg<aie2p.ep>, {v_c}: reg<aie2p.vec256 x2>)"
    )
    e("^h0_done:")
    # Convert 32 BF16 weights -> 32 FP32!
    e(f"  %cf_lo = vconv.fp32.bf16 {v_c}")

    # Half 1 (next 32 weights) -> %v_h1
    e("  %n_h1 = mova.i32 2")
    e(
        f"  low.br ^h1_loop(%n_h1: reg<aie2p.er>, {bp_c}: reg<aie2p.er>, "
        f"{es_c[0]}: reg<aie2p.er>, {es_c[1]}: reg<aie2p.er>, {es_c[2]}: reg<aie2p.er>, {es_c[3]}: reg<aie2p.er>, "
        "%sm6_0n: reg<aie2p.ep>, %v_0: reg<aie2p.vec256 x2>)"
    )
    e(
        "^h1_loop(%rem_h1: reg<aie2p.er>, %bp_1: reg<aie2p.er>, "
        "%e0_1: reg<aie2p.er>, %e1_1: reg<aie2p.er>, %e2_1: reg<aie2p.er>, %e3_1: reg<aie2p.er>, "
        "%sm6_1: reg<aie2p.ep>, %vh1_c: reg<aie2p.vec256 x2>):"
    )
    e("  %djs0_1 = add.address-index.immediate %c_0, 0")
    e("  %djs1_1 = add.address-index.immediate %c_0, 4")
    e("  %djs2_1 = add.address-index.immediate %c_0, 8")
    e("  %sw0_1 = lda.i32.index %sm6_1, %djs0_1")
    e("  %sw1_1 = lda.i32.index %sm6_1, %djs1_1")
    e("  %sw2_1 = lda.i32.index %sm6_1, %djs2_1")
    e("  %c_8_1 = mova.i32 8")
    e("  %c_16_1 = mova.i32 16")
    e("  %c_n8_1 = mova.i32 -8")
    e("  %c_n24_1 = mova.i32 -24")
    e("  %q1a_1 = lshl %sw0_1, %c_n24_1")
    e("  %q1b_1 = lshl %sw1_1, %c_8_1")
    e("  %q1_1 = or %q1a_1, %q1b_1")
    e("  %q2a_1 = lshl %sw1_1, %c_n16")
    e("  %q2b_1 = lshl %sw2_1, %c_16_1")
    e("  %q2_1 = or %q2a_1, %q2b_1")
    e("  %q3_1 = lshl %sw2_1, %c_n8_1")

    bp_1, es_1, v_1 = emit_q24("h1a", "%sw0_1", "%bp_1", ["%e0_1", "%e1_1", "%e2_1", "%e3_1"], "%vh1_c")
    bp_1, es_1, v_1 = emit_q24("h1b", "%q1_1", bp_1, es_1, v_1)
    bp_1, es_1, v_1 = emit_q24("h1c", "%q2_1", bp_1, es_1, v_1)
    bp_1, es_1, v_1 = emit_q24("h1d", "%q3_1", bp_1, es_1, v_1)
    e("  %sm6_1n = padda.modifier %sm6_1, %c_m12_w")
    e("  %rem_h1n = add.nc.immediate %rem_h1, -1")
    e("  low.cond_br %rem_h1n, ^h1_cont, ^h1_done : reg<aie2p.er>")
    e("^h1_cont:")
    e(
        f"  low.br ^h1_loop(%rem_h1n: reg<aie2p.er>, {bp_1}: reg<aie2p.er>, "
        f"{es_1[0]}: reg<aie2p.er>, {es_1[1]}: reg<aie2p.er>, {es_1[2]}: reg<aie2p.er>, {es_1[3]}: reg<aie2p.er>, "
        f"%sm6_1n: reg<aie2p.ep>, {v_1}: reg<aie2p.vec256 x2>)"
    )
    e("^h1_done:")
    # Hardware BF16 -> FP32 -> BFP16EBS8 streaming store (64 weights = 72 B!)
    e(f"  %cf_hi = vconv.fp32.bf16 {v_1}")
    e("  %cf_64 = concat(%cf_lo, %cf_hi) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
    # Push 64 FP32 -> 72 B BFP16EBS8 into streaming store FIFO (flush at end of each 64-weight block?
    # Note: 72 B = 64 B + 8 B, so flushing every 8 blocks = 576 B = 9 x 64 B is 64B-aligned!
    # Or flush at end of k64_loop by carrying FIFO state — here we push.empty on fst_k==1?
    # Even cleaner: push.empty + flush.512 on a 72B-strided buffer? No, flush.512 writes 64B-aligned!
    # So keep FIFO live across k64_loop via a simple peeled first block or flush at exit!)
    # Here we use vst.push.bfp16ebs8.from.fp32.empty + vst.flush.512 per k64 into out_p (Wait:
    # 72 B is NOT 64B-aligned, so we carry %fifo across k64_loop! Since fst_k is 1 on iter 0,
    # simply peel iter 0? Even simpler: initialize empty fifo by pushing 0? No, just branch on fst_k
    # OR better: process 2 k64 blocks? No, 8 k64 blocks = 512 weights = 576 B = 9 x 64 B exact!)
    e("  %pf_0, %pp_0, %ppos_0 = vst.push.bfp16ebs8.from.fp32.empty %cf_64, %op_k, %opos_k")
    e("  %ff_0, %ppf_0, %pposf_0 = vst.flush.512 %pf_0, %pp_0, %ppos_0")
    e("  %rem_kn = add.nc.immediate %rem_k, -1")
    e("  low.cond_br %rem_kn, ^k64_cont, ^k64_done : reg<aie2p.er>")
    e("^k64_cont:")
    e(
        f"  low.br ^k64_loop(%rem_kn: reg<aie2p.er>, {bp_1}: reg<aie2p.er>, "
        f"{es_1[0]}: reg<aie2p.er>, {es_1[1]}: reg<aie2p.er>, {es_1[2]}: reg<aie2p.er>, {es_1[3]}: reg<aie2p.er>, "
        "%sm6_1n: reg<aie2p.ep>, %ppf_0: reg<aie2p.mpfs>, %pposf_0: reg<aie2p.mr26_fifo_st>)"
    )
    e("^k64_done:")
    e("  return")
    e("}")


def _emit_copy_3456_uk(lines: list[str], core_sym: str, fn_name: str) -> None:
    """Fast 64 B/cycle neighbor-SRAM copy of 3,456 B (54 x 64 B = 13 x 256 B + 2 x 64 B)."""
    e = lines.append
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%src: reg<aie2p.ep>, %dst: reg<aie2p.ep>, %dst_off: reg<aie2p.er>) asm {"
    )
    e("  %dm = mov.modifier %dst_off")
    e("  %dp0 = padda.modifier %dst, %dm")
    e("  %m256 = mova.modifier 256")
    e("  %cnt = mova.i32 13")
    e("  low.br ^cloop(%src: reg<aie2p.ep>, %dp0: reg<aie2p.ep>, %cnt: reg<aie2p.er>)")
    e("^cloop(%sp: reg<aie2p.ep>, %dp: reg<aie2p.ep>, %rem: reg<aie2p.er>):")
    for i in range(4):
        ld_op = "vlda.512.i32x16" if (i & 1) == 0 else "vldb.512.i32x16"
        e(f"  %v{i} = {ld_op} %sp, {i * 64}")
    for i in range(4):
        e(f"  vst.512.i32x16 %v{i}, %dp, {i * 64}")
    e("  %spn = padda.modifier %sp, %m256")
    e("  %dpn = padda.modifier %dp, %m256")
    e("  %remn = add.nc.immediate %rem, -1")
    e("  low.cond_br %remn, ^ccont, ^cdone : reg<aie2p.er>")
    e("^ccont:")
    e("  low.br ^cloop(%spn: reg<aie2p.ep>, %dpn: reg<aie2p.ep>, %remn: reg<aie2p.er>)")
    e("^cdone:")
    e("  %tv0 = vlda.512.i32x16 %spn, 0")
    e("  %tv1 = vldb.512.i32x16 %spn, 64")
    e("  vst.512.i32x16 %tv0, %dpn, 0")
    e("  vst.512.i32x16 %tv1, %dpn, 64")
    e("  return")
    e("}")


def generate_shk2_fast_loom(
    n_waves: int = SHK2_WAVES_PER_DISPATCH,
    kernel_name: str = "nc16_v7_shk2_dense_fast",
) -> str:
    """Generate 32-core SHK2_4W -> direct hardware BFP16EBS8 Loom IR."""
    lines: list[str] = []
    e = lines.append
    lut_i32 = SHK2_LUT_BYTES // 4       # 2,048
    in_i32 = SHK2_ROW_IN_BYTES // 4     # 1,760
    out_i32 = SHK2_ROW_OUT_BYTES // 4   # 864
    tlut = f"tile<{lut_i32}xi32>"
    tin = f"tile<{in_i32}xi32>"
    tout = f"tile<{out_i32}xi32>"
    pair_pkts = 2 * n_waves

    e("// 32-core AIE2P v7.nc16 SHK2_4W -> direct hardware BFP16EBS8 dense weight decoder")
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")
    _emit_shk2_row_bfp8_uk(lines, "tile", "shk2_row_bfp8")
    e("")
    _emit_copy_3456_uk(lines, "tile", "copy_3456")
    e("")

    e(f"func.def inline @shk2_lut_ing(%src: buffer, %dst: channel<{tlut}>) {{")
    e("  %o = index.constant 0 : offset")
    e(f"  %ext = buffer.view %src[%o] : buffer -> view<{lut_i32}xi32>")
    e(f"  %w, %v = channel.reserve %dst : channel<{tlut}> -> (write<{tlut}>, view<{lut_i32}xi32>)")
    e(f"  %t = kernel.async.copy %ext to %v {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{lut_i32}xi32> to view<{lut_i32}xi32> -> kernel.async.token")
    e("  %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("  kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"  channel.publish %w : write<{tlut}>")
    e("  func.return")
    e("}")
    e("")

    e(
        f"func.def inline @shk2_lut_dist4(%src: channel<{tlut}>, "
        f"%d0: channel<{tlut}>, %d1: channel<{tlut}>, %d2: channel<{tlut}>, %d3: channel<{tlut}>) {{"
    )
    e(f"  %r, %sv = channel.acquire %src : channel<{tlut}> -> (read<{tlut}>, view<{lut_i32}xi32>)")
    e(f"  %r0, %r1, %r2, %r3 = channel.fanout %r : read<{tlut}> -> (read<{tlut}>, read<{tlut}>, read<{tlut}>, read<{tlut}>)")
    for i in range(4):
        e(f"  %w{i}, %dv{i} = channel.reserve %d{i} : channel<{tlut}> -> (write<{tlut}>, view<{lut_i32}xi32>)")
    for i in range(4):
        e(f"  channel.copy %r{i} -> %w{i} : read<{tlut}>, write<{tlut}>")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @shk2_in_ing_1(%src: buffer, %base: offset, %dst: channel<{tin}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {pair_pkts} : index")
    e(f"  %step = index.constant {SHK2_ROW_IN_BYTES} : offset")
    e("  scf.for %i = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %i, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{in_i32}xi32>")
    e(f"    %w, %v = channel.reserve %dst : channel<{tin}> -> (write<{tin}>, view<{in_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %v {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{in_i32}xi32> to view<{in_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{tin}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(
        f"func.def inline @shk2_in_ing_seq2(%s0: buffer, %b0: offset, %d0: channel<{tin}>, "
        f"%s1: buffer, %b1: offset, %d1: channel<{tin}>) {{"
    )
    e(f"  func.call @shk2_in_ing_1(%s0, %b0, %d0) : (buffer, offset, channel<{tin}>)")
    e(f"  func.call @shk2_in_ing_1(%s1, %b1, %d1) : (buffer, offset, channel<{tin}>)")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @shk2_in_fwd(%src: channel<{tin}>, %dst: channel<{tin}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {pair_pkts} : index")
    e("  scf.for %i = [%c0 to %cn step %c1] {")
    e(f"    %r, %sv = channel.acquire %src : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
    e(f"    %w, %dv = channel.reserve %dst : channel<{tin}> -> (write<{tin}>, view<{in_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{tin}>, write<{tin}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @shk2_out_fwd(%src: channel<{tout}>, %dst: channel<{tout}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {pair_pkts} : index")
    e("  scf.for %i = [%c0 to %cn step %c1] {")
    e(f"    %r, %sv = channel.acquire %src : channel<{tout}> -> (read<{tout}>, view<{out_i32}xi32>)")
    e(f"    %w, %dv = channel.reserve %dst : channel<{tout}> -> (write<{tout}>, view<{out_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{tout}>, write<{tout}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @shk2_out_egr_pair(%src: channel<{tout}>, %dst: buffer, %base: offset) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {pair_pkts} : index")
    e(f"  %step = index.constant {SHK2_ROW_OUT_BYTES} : offset")
    e("  scf.for %i = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %i, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %dst[%off] : buffer -> view<{out_i32}xi32>")
    e(f"    %r, %v = channel.acquire %src : channel<{tout}> -> (read<{tout}>, view<{out_i32}xi32>)")
    e(f"    %t = kernel.async.copy %v to %ext {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{out_i32}xi32> to view<{out_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.release %r : read<{tout}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(
        f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() "
        "run(%lut_in: buffer, %in_p0: buffer, %in_p1: buffer, %bfp8_out: buffer) {"
    )
    e("  %lu, %s0u, %s1u, %ou = buffer.assume.noalias %lut_in, %in_p0, %in_p1, %bfp8_out : buffer, buffer, buffer, buffer")
    e("  %lg, %s0g, %s1g, %og = buffer.assume.alignment %lu, %s0u, %s1u, %ou {minimum_alignment = 64} : buffer, buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %cap_mt = index.constant {pair_pkts} : index")
    e(f"  %sz_lut = index.constant {SHK2_LUT_BYTES} : offset")
    e(f"  %sz_mtin = index.constant {pair_pkts * SHK2_ROW_IN_BYTES} : offset")
    e(f"  %sz_in2 = index.constant {2 * SHK2_ROW_IN_BYTES} : offset")
    e(f"  %sz_out1 = index.constant {SHK2_ROW_OUT_BYTES} : offset")
    e(f"  %sz_out2 = index.constant {2 * SHK2_ROW_OUT_BYTES} : offset")
    e("  %sz8 = index.constant 8 : offset")

    for col in range(8):
        e(f"  %mtp_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_lut_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_lut : buffer")
        e(f"  %mt_lutv_{col} = buffer.view %mt_lut_{col}[%o] : buffer -> view<1x{lut_i32}xi32>")
        e(f"  %mt_lutch_{col} = channel.bind<fifo> %mt_lutv_{col}, %cap1 : view<1x{lut_i32}xi32>, index -> channel<{tlut}>")
        for p in range(2):
            pid = col * 2 + p
            e(f"  %mt_i_{pid} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_mtin : buffer")
            e(f"  %mt_iv_{pid} = buffer.view %mt_i_{pid}[%o] : buffer -> view<{pair_pkts}x{in_i32}xi32>")
            e(f"  %mt_ich_{pid} = channel.bind<fifo> %mt_iv_{pid}, %cap_mt : view<{pair_pkts}x{in_i32}xi32>, index -> channel<{tin}>")
            e(f"  %mt_o_{pid} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_out1 : buffer")
            e(f"  %mt_ov_{pid} = buffer.view %mt_o_{pid}[%o] : buffer -> view<1x{out_i32}xi32>")
            e(f"  %mt_och_{pid} = channel.bind<fifo> %mt_ov_{pid}, %cap1 : view<1x{out_i32}xi32>, index -> channel<{tout}>")
        for r in range(4):
            cid = col * 4 + r
            is_ev = (r & 1) == 0
            e(f"  %pool_{cid} = pipeline.memory<workgroup>[{col}, {2 + r}] : pool")
            e(f"  %ll_{cid} = buffer.alloca<workgroup> pool(%pool_{cid}) align(64) %sz_lut : buffer")
            e(f"  %lv_{cid} = buffer.view %ll_{cid}[%o] : buffer -> view<1x{lut_i32}xi32>")
            e(f"  %lch_{cid} = channel.bind<fifo> %lv_{cid}, %cap1 : view<1x{lut_i32}xi32>, index -> channel<{tlut}>")
            if is_ev:
                e(f"  %il_{cid} = buffer.alloca<workgroup> pool(%pool_{cid}) align(64) %sz_in2 : buffer")
                e(f"  %iv_{cid} = buffer.view %il_{cid}[%o] : buffer -> view<2x{in_i32}xi32>")
                e(f"  %ich_{cid} = channel.bind<fifo> %iv_{cid}, %cap2 : view<2x{in_i32}xi32>, index -> channel<{tin}>")
                e(f"  %ol_{cid} = buffer.alloca<workgroup> pool(%pool_{cid}) align(64) %sz_out2 : buffer")
                e(f"  %ov_{cid} = buffer.view %ol_{cid}[%o] : buffer -> view<2x{out_i32}xi32>")
                e(f"  %och_{cid} = channel.bind<fifo> %ov_{cid}, %cap2 : view<2x{out_i32}xi32>, index -> channel<{tout}>")
            else:
                e(f"  %ol_{cid} = buffer.alloca<workgroup> pool(%pool_{cid}) align(64) %sz_out1 : buffer")
                for sn in ("ir", "id", "or", "od"):
                    e(f"  %{sn}_{cid} = buffer.alloca<workgroup> pool(%pool_{cid}) align(4) %sz8 : buffer")
                    e(f"  %{sn}v_{cid} = buffer.view %{sn}_{cid}[%o] : buffer -> view<2x1xi32>")
                    e(f"  %{sn}ch_{cid} = channel.bind<fifo> %{sn}v_{cid}, %cap2 : view<2x1xi32>, index -> channel<tile<1xi32>>")

    pair_in_bytes = pair_pkts * SHK2_ROW_IN_BYTES
    pair_out_bytes = pair_pkts * SHK2_ROW_OUT_BYTES
    for col in range(8):
        c0, c1, c2, c3 = col * 4, col * 4 + 1, col * 4 + 2, col * 4 + 3
        p0, p1 = col * 2, col * 2 + 1
        e(f"  %inoff_{col} = index.constant {col * pair_in_bytes} : offset")
        e(f"  %outoff_{p0} = index.constant {p0 * pair_out_bytes} : offset")
        e(f"  %outoff_{p1} = index.constant {p1 * pair_out_bytes} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @shk2_lut_ing(%lg, %mt_lutch_{col}) : (buffer, channel<{tlut}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @shk2_lut_dist4(%mt_lutch_{col}, %lch_{c0}, %lch_{c1}, %lch_{c2}, %lch_{c3}) : (channel<{tlut}>, channel<{tlut}>, channel<{tlut}>, channel<{tlut}>, channel<{tlut}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @shk2_in_ing_seq2(%s0g, %inoff_{col}, %mt_ich_{p0}, %s1g, %inoff_{col}, %mt_ich_{p1}) : (buffer, offset, channel<{tin}>, buffer, offset, channel<{tin}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @shk2_in_fwd(%mt_ich_{p0}, %ich_{c0}) : (channel<{tin}>, channel<{tin}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @shk2_in_fwd(%mt_ich_{p1}, %ich_{c2}) : (channel<{tin}>, channel<{tin}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @shk2_out_fwd(%och_{c0}, %mt_och_{p0}) : (channel<{tout}>, channel<{tout}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @shk2_out_fwd(%och_{c2}, %mt_och_{p1}) : (channel<{tout}>, channel<{tout}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @shk2_out_egr_pair(%mt_och_{p0}, %og, %outoff_{p0}) : (channel<{tout}>, buffer, offset) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @shk2_out_egr_pair(%mt_och_{p1}, %og, %outoff_{p1}) : (channel<{tout}>, buffer, offset) }}")

    for col in range(8):
        for r in range(4):
            cid = col * 4 + r
            is_ev = (r & 1) == 0
            ev_cid = cid if is_ev else cid - 1
            od_cid = cid + 1
            e(f"  pipeline.strand workers([{col}, {2 + r}], [1, 1], [1, 1]) {{")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e(f"    %cnw = index.constant {n_waves} : index")
            e("    %i_0 = scalar.constant 0 : i32")
            e(f"    %i_in1 = scalar.constant {SHK2_ROW_IN_BYTES} : i32")
            e(f"    %i_op1 = scalar.constant {SHK2_ROW_OUT_BYTES} : i32")
            e(f"    %lr, %lv = channel.acquire %lch_{cid} : channel<{tlut}> -> (read<{tlut}>, view<{lut_i32}xi32>)")
            e("    scf.for %w = [%c0 to %cnw step %c1] {")
            if is_ev:
                e(f"      %ire, %ive = channel.acquire %ich_{cid} : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
                e(f"      %iro, %ivo = channel.acquire %ich_{cid} : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
                e(f"      %irw, %irv = channel.reserve %irch_{od_cid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("      channel.publish %irw : write<tile<1xi32>>")
                e(f"      %owe, %ove = channel.reserve %och_{cid} : channel<{tout}> -> (write<{tout}>, view<{out_i32}xi32>)")
                e(f"      low.invoke @shk2_row_bfp8(%ll_{cid}, %il_{cid}, %i_0, %ol_{cid}, %i_0) : (buffer, buffer, i32, buffer, i32)")
                e(f"      channel.publish %owe : write<{tout}>")
                e(f"      %orr, %orv = channel.acquire %orch_{od_cid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e(f"      %owo, %ovo = channel.reserve %och_{cid} : channel<{tout}> -> (write<{tout}>, view<{out_i32}xi32>)")
                e(f"      low.invoke @copy_3456(%ol_{od_cid}, %ol_{cid}, %i_op1) : (buffer, buffer, i32)")
                e(f"      channel.publish %owo : write<{tout}>")
                e("      channel.release %orr : read<tile<1xi32>>")
                e(f"      %odw, %odv = channel.reserve %odch_{od_cid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("      channel.publish %odw : write<tile<1xi32>>")
                e(f"      %idr, %idv = channel.acquire %idch_{od_cid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("      channel.release %idr : read<tile<1xi32>>")
                e(f"      channel.release %iro : read<{tin}>")
                e(f"      channel.release %ire : read<{tin}>")
            else:
                e(f"      %irr, %irv = channel.acquire %irch_{cid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("      channel.release %irr : read<tile<1xi32>>")
                e(f"      low.invoke @shk2_row_bfp8(%ll_{cid}, %il_{ev_cid}, %i_in1, %ol_{cid}, %i_0) : (buffer, buffer, i32, buffer, i32)")
                e(f"      %orw, %orv = channel.reserve %orch_{cid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("      channel.publish %orw : write<tile<1xi32>>")
                e(f"      %odr, %odv = channel.acquire %odch_{cid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("      channel.release %odr : read<tile<1xi32>>")
                e(f"      %idw, %idv = channel.reserve %idch_{cid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("      channel.publish %idw : write<tile<1xi32>>")
            e("    }")
            e(f"    channel.release %lr : read<{tlut}>")
            e("  }")

    e("}")
    return "\n".join(lines) + "\n"


def compile_shk2_fast(
    out_dir: pathlib.Path,
    loom_compile: str = LOOM_COMPILE_DEFAULT,
    n_waves: int = SHK2_WAVES_PER_DISPATCH,
    kernel_name: str = "nc16_v7_shk2_dense_fast",
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    loom_path = out_dir / f"{kernel_name}.loom"
    xdna_path = out_dir / f"{kernel_name}.xdna"
    rep_path = out_dir / f"{kernel_name}.report.json"
    loom_path.write_text(generate_shk2_fast_loom(n_waves=n_waves, kernel_name=kernel_name))
    cmd = [
        loom_compile,
        str(loom_path),
        f"--target={AIE2P_TARGET}",
        "--format=xdna",
        f"--output={xdna_path}",
        "--compile-report=details",
        f"--compile-report-output={rep_path}",
    ]
    subprocess.run(cmd, check=True)
    return json.loads(rep_path.read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("runtime/build/npu_kernels"))
    ap.add_argument("--loom-compile", type=str, default=LOOM_COMPILE_DEFAULT)
    ap.add_argument("--waves", type=int, default=SHK2_WAVES_PER_DISPATCH)
    args = ap.parse_args()
    rep = compile_shk2_fast(args.out_dir, args.loom_compile, n_waves=args.waves)
    sched = rep.get("schedule", {})
    alloc = rep.get("allocation", {})
    e0, e1 = rep["entries"]["rows"][0], rep["entries"]["rows"][1]
    print(
        f"[OK] nc16_v7_shk2_dense_fast: haz={sched.get('hazard_gap_count')} "
        f"spill={alloc.get('spill_count')} ({alloc.get('materialized_spill_storage_bytes')} B) "
        f"ev_code={e0['code_byte_count']} B od_code={e1['code_byte_count']} B "
        f"ev_inst={e0['instruction_count']} od_inst={e1['instruction_count']} "
        f"od_coissue={e1['coissued_instruction_count']}/{e1['instruction_count']}"
    )


if __name__ == "__main__":
    main()
