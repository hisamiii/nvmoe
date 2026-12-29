#!/usr/bin/env python3
"""VLIW-pipelined XDNA2 AIE2P kernel generator for NC16-v7 DWZ48 -> 4K Dense BFP16EBS8.

Covers 100% of the 32 `NC16_CODEC_BF16_DWZ48` dense w2 tensors in `v7.nc16`:
  - 28 x `shared_experts.w2.weight` (N=3072, K=4096, flags=0x2 SHIFT_COL)
  -  4 x `ffn.ffn.w2.weight`        (N=3072, K=12288, flags=0x2 SHIFT_COL)

Zero-CPU-transpose K8-lockstep architecture:
  - In DWZ48, each column `k` has 64 lanes `l = 0..63` and `S = N/64 = 48` chain steps
    (`n_pairs = 24`, `n_tiles = 3`), where lane `l` at step `s` produces row `r = 64*s + l`.
  - Processing **8 consecutive K columns (`k0..k0+7`) x 8 consecutive lanes (`l0..l0+7`)**
    on each AIE2P core produces exact `[48_step, 8_row, 8_K]` = 48 x 64 BF16 weights ->
    directly fed into hardware `vconv.fp32.bf16` + `vst.push.bfp16ebs8.from.fp32` to emit
    exact `[48_step, 8_row, 9_B]` = `3,456 B` (`6 * 576 B = 54 * 64 B` exact!) in native
    4K dense B-tile `[8_r, 9_B]` order (half of `[16_r, 9_B]`, ZERO row-major BF16 bounce!).
  - Bit-exact 2-way 10-bit LSB-first tANS (`1024 x u32 = 4 KiB` LUT fanned out via
    `channel.fanout`), including bit-31 inline 10-bit escapes read **BEFORE** tANS transitions
    (exact ordering of `runtime/nc16_v7_npu_repack.cc:1344-1363` & `packer/dense_w2_zskip_codec.c`!),
    `sm6` sign+mant5 side stream, and per-column `base_col[k]` (`SHIFT_COL`)!
  - Measured across all 32 real DWZ48 tensors in `v7.nc16`: `max_ml = 25` u32 words/lane
    (avg `8.7`); allocated `28` u32 words (`112 B`) per `(col, lane)` (+zero sentinel).

Core L1 SRAM budget (<= 64 KiB):
  - ev core: 4,096 (LUT) + 2*9,536 (in cap=2) + 2*3,456 (out cap=2) + 6,144 (bf16_tile)
             = 36,224 B (35.4 KiB << 64 KiB!)
  - od core: 4,096 (LUT) + 3,456 (out cap=1) + 6,144 (bf16_tile)
             = 13,696 B (13.4 KiB << 64 KiB!)
MemTile SRAM per col (waves=8 -> 16 pkts/pair):
  - 4,096 (LUT) + 2*16*9,536 (in) + 2*3,456 (out) = 316,160 B (308.8 KiB <= 512 KiB!)
  - 1 dispatch = 8 waves x 32 cores = 256 packets = 32 `k8` tiles = 256 K cols x 3072 rows
    = 786,432 weights/dispatch (16 dispatches for K=4096, 48 dispatches for K=12288)!
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess

LOOM_COMPILE_DEFAULT = (
    "/home/q/Development/Scratch/loom-main/build/loom/src/loom/tools/loom-compile/loom-compile"
)
AIE2P_TARGET = "amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11"

DWZ_LUT_BYTES = 4096            # 1024 x u32 exact on-disk BFK2_V5 LUT
DWZ_HDR_BYTES = 64              # u32[0..7] = base_col[0..7] (unsigned u8 in u32)
DWZ_SM6_BYTES = 2304            # [8_col, 8_lane, 3_tile, 3_u32] = 576 u32 = 2,304 B (9 u32/col/lane = 36 B)
DWZ_MAX_ML = 28                 # > real max_ml=25 across all 32 v7 DWZ48 tensors (+3 sentinel words!)
DWZ_S1_BYTES = 8 * 8 * DWZ_MAX_ML * 4  # 7,168 B: [8_col, 8_lane, 28_u32] (112 B/col/lane)
DWZ_PKT_IN_BYTES = DWZ_HDR_BYTES + DWZ_SM6_BYTES + DWZ_S1_BYTES  # 9,536 B (149 * 64 B)
DWZ_PKT_OUT_BYTES = 48 * 8 * 9  # 3,456 B = 6 x 576 B = 54 * 64 B (exact!)
DWZ_BF16_TILE_BYTES = 48 * 8 * 8 * 2  # 6,144 B = [48_step, 8_lane, 8_col] BF16 (128 B/step)
DWZ_WAVES_PER_DISPATCH = 8      # 8 waves x 32 cores = 256 pkts = 256 K cols x 3072 N rows


def _emit_dwz_dec_col_lane_uk(lines: list[str], core_sym: str, fn_name: str) -> None:
    """Bit-exact VLIW 2-way 10-bit LSB-first tANS + escape + sm6 decoder for 1 (col, lane) = 48 weights!

    Input layout in `in_p = in_base + in_slot_off`:
      +0..31        : base_col[0..7] u32
      +64..2367     : sm6[col*8 + lane][3_tile][3_u32] (stride 36 B per (col, lane)!)
      +2368..9535   : s1[col*8 + lane][28_u32] (stride 112 B per (col, lane)!)
    Output:
      Writes 48 BF16 weights (`s = 0..47`) to `bf16_tile[s * 128 + lane * 16 + col * 2]`
      via `st.s16` (stride `128 B` between consecutive steps `s` and `s+1`)!

    Bit-exact LSB-first bitbuffer (`bp` bit offset into 112 B lane stream, `w0` bits[0..19]=init st0/st1,
    `bp` starts at `20`!):
      Per pair `0..23` (steps `2*pair`, `2*pair+1`):
      1. `e0 = lut[st0]`, `e1 = lut[st1]`.
      2. **ESCAPES FIRST** (`DecodeDenseBf16Internal:1344-1356`):
         - If `e0 & 0x80000000`: read 10 LSB bits at `bp`, `bp += 10`, `de0 = raw10>>2`, `m2_0 = raw10&3`.
         - Else: `sym0 = (e0>>24)&0x3F`, `de0 = (sym0>>2) - 9`, `m2_0 = sym0&3`.
         - Same for `e1`!
      3. **tANS TRANSITIONS SECOND** (`DecodeDenseBf16Internal:1357-1363`):
         - `nb0 = (e0>>10)&15`, `mk0 = (e0>>14)&0x1FF`, `st0 = (e0&0x3FF) + (read_lsb(bp) & mk0)`, `bp += nb0`.
         - `nb1 = (e1>>10)&15`, `mk1 = (e1>>14)&0x1FF`, `st1 = (e1&0x3FF) + (read_lsb(bp) & mk1)`, `bp += nb1`.
      4. `sm6` tile `t = pair >> 3`, `within_pair = pair & 7`:
         - Pre-expanded into 12 `q24` words (24 pairs = 48 x 6-bit `a0, a1` values!).
      5. BF16: `((a & 32)<<10) | (((b + de) & 255)<<7) | (m2<<5) | (a & 31)`.
    """
    e = lines.append
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%lut_base: reg<aie2p.ep>, %in_base: reg<aie2p.ep>, %in_slot_off: reg<aie2p.er>, "
        "%bf16_tile: reg<aie2p.ep>, %col_idx: reg<aie2p.er>, %lane_idx: reg<aie2p.er>) asm {"
    )
    e("  %c_0 = mova.i32 0")
    e("  %c_1 = mova.i32 1")
    e("  %c_2 = mova.i32 2")
    e("  %c_3 = mova.i32 3")
    e("  %c_4 = mova.i32 4")
    e("  %c_36 = mova.i32 36")
    e("  %c_112 = mova.i32 112")
    e("  %v_0 = vbcst.32 %c_0")

    e("  %m_ins = mov.modifier %in_slot_off")
    e("  %in_p = padda.modifier %in_base, %m_ins")
    e("  %in_cp0 = copy %in_p : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %in_cp1 = copy %in_p : reg<aie2p.ep> -> reg<aie2p.ep>")

    # Load base_col[col_idx] at in_p + col_idx * 4
    e("  %bc_off = lshl %col_idx, %c_2")
    e("  %dj_bc = mov.address-index %bc_off")
    e("  %b_u8 = lda.i32.index %in_cp0, %dj_bc")
    e("  %b_m9 = add %b_u8, -9")
    e("  %c_7p = mova.i32 7")
    e("  %b_m9_s7 = lshl %b_m9, %c_7p")
    e("  %vm0 = vpush.hi.32 %v_0, %b_u8")
    e("  %vmeta = vpush.hi.32 %vm0, %b_m9_s7")

    # cl_idx = col_idx * 8 + lane_idx
    e("  %c_s3 = lshl %col_idx, %c_3")
    e("  %cl_idx = add.nc %c_s3, %lane_idx")

    # sm6_p = in_p + 64 + cl_idx * 36
    e("  %sm_rel = mul %cl_idx, %c_36")
    e("  %sm_off = add.nc.immediate %sm_rel, 64")
    e("  %m_sm = mov.modifier %sm_off")
    e("  %sm6_p = padda.modifier %in_cp1, %m_sm")

    # s1_p = in_p + 2368 + cl_idx * 112
    e("  %s1_rel = mul %cl_idx, %c_112")
    e("  %c_2368 = mov.i32 2368")
    e("  %s1_off = add.nc %s1_rel, %c_2368")
    e("  %m_s1 = mov.modifier %s1_off")
    e("  %s1_p = padda.modifier %in_p, %m_s1")

    # bf_p0 = bf16_tile + lane_idx * 16 + col_idx * 2
    e("  %l_s4 = lshl %lane_idx, %c_4")
    e("  %c_s1 = lshl %col_idx, %c_1")
    e("  %bf_off = add.nc %l_s4, %c_s1")
    e("  %m_bf = mov.modifier %bf_off")
    e("  %bf_p0 = padda.modifier %bf16_tile, %m_bf")

    # Read w0 at s1_p[0]: st0 = w0 & 0x3FF, st1 = (w0 >> 10) & 0x3FF; bp starts at 20!
    e("  %dj_w0 = add.address-index.immediate %c_0, 0")
    e("  %w0_init = lda.i32.index %s1_p, %dj_w0")
    e("  %c_m1023 = mov.i32 1023")
    e("  %c_n10p = mova.i32 -10")
    e("  %st0_0 = and %w0_init, %c_m1023")
    e("  %w0_s10 = lshl %w0_init, %c_n10p")
    e("  %st1_0 = and %w0_s10, %c_m1023")
    e("  %st0_off = lshl %st0_0, %c_2")
    e("  %st1_off = lshl %st1_0, %c_2")
    e("  %dj_e0 = mov.address-index %st0_off")
    e("  %dj_e1 = mov.address-index %st1_off")
    e("  %e0_0 = lda.i32.index %lut_base, %dj_e0")
    e("  %e1_0 = lda.i32.index %lut_base, %dj_e1")

    # Pre-expand all 3 sm6 tiles (9 u32 words -> 12 q24 words -> packed in 1 vec512 lanes 4..15!)
    e("  %c_8p = mova.i32 8")
    e("  %c_16p = mova.i32 16")
    e("  %c_n8p = mova.i32 -8")
    e("  %c_n16p = mova.i32 -16")
    e("  %c_n24p = mova.i32 -24")
    cur_vq = "%v_0"
    for t in range(3):
        for w in range(3):
            e(f"  %dj_sm_{t}_{w} = add.address-index.immediate %c_0, {(t * 3 + w) * 4}")
            e(f"  %sw_{t}_{w} = lda.i32.index %sm6_p, %dj_sm_{t}_{w}")
        e(f"  %qv_{t}_0 = copy %sw_{t}_0 : reg<aie2p.er> -> reg<aie2p.er>")
        e(f"  %q1a_{t} = lshl %sw_{t}_0, %c_n24p")
        e(f"  %q1b_{t} = lshl %sw_{t}_1, %c_8p")
        e(f"  %qv_{t}_1 = or %q1a_{t}, %q1b_{t}")
        e(f"  %q2a_{t} = lshl %sw_{t}_1, %c_n16p")
        e(f"  %q2b_{t} = lshl %sw_{t}_2, %c_16p")
        e(f"  %qv_{t}_2 = or %q2a_{t}, %q2b_{t}")
        e(f"  %qv_{t}_3 = lshl %sw_{t}_2, %c_n8p")
        for qi in range(4):
            e(f"  %vpq_{t}_{qi} = vpush.hi.32 {cur_vq}, %qv_{t}_{qi}")
            cur_vq = f"%vpq_{t}_{qi}"

    # Loop 12 q24 words (each q24 = 2 pairs = 4 steps = 4 weights -> 12 * 4 = 48 weights total!)
    # Notice: 12 iters x 2 pairs/iter lets us shift %vq once per iter (4 bytes) and advance %bfp by 512 B!
    e("  %bp_init = mova.i32 20")
    e("  %rem0 = mova.i32 12")
    e("  %m128 = mova.modifier 128")
    e("  %c_4v = mova.i32 4")
    e("  %c_n3 = mova.i32 -3")
    e("  %c_n4 = mova.i32 -4")
    e("  %c_n10 = mova.i32 -10")
    e("  %c_n14 = mova.i32 -14")
    e("  %c_n19 = mova.i32 -19")
    e("  %c_n31 = mova.i32 -31")
    e("  %c_m15 = mova.i32 15")
    e("  %c_m31 = mova.i32 31")
    e("  %c_m511 = mova.i32 511")

    e(
        f"  low.br ^q_loop(%rem0: reg<aie2p.er>, %bp_init: reg<aie2p.er>, "
        f"%e0_0: reg<aie2p.er>, %e1_0: reg<aie2p.er>, %bf_p0: reg<aie2p.ep>, {cur_vq}: reg<aie2p.vec256 x2>)"
    )

    e(
        "^q_loop(%rem: reg<aie2p.er>, %bp_in: reg<aie2p.er>, "
        "%e0_in: reg<aie2p.er>, %e1_in: reg<aie2p.er>, %bfp_in: reg<aie2p.ep>, %vq: reg<aie2p.vec256 x2>):"
    )
    e("  %q24 = vextract.32.imm %vq, 4")
    e("  %vq_n = vshift %vq, %v_0, %c_4v")

    # Emit 2 consecutive pairs (sub_p = 0: steps 0,1 from q24[11:0]; sub_p = 1: steps 2,3 from q24[23:12])
    cur_bp, cur_e0, cur_e1, cur_bfp = "%bp_in", "%e0_in", "%e1_in", "%bfp_in"
    for sp in range(2):
        # Check bit-31 escape on e0 or e1!
        e(f"  %eor_{sp} = or {cur_e0}, {cur_e1}")
        e(f"  %eflg_{sp} = lshl %eor_{sp}, %c_n31")
        e(f"  low.cond_br %eflg_{sp}, ^esc_{sp}, ^fast_{sp} : reg<aie2p.er>")

        # --- FAST PATH (99.9%+): ZERO escapes -> 2-way LSB-first tANS transitions + algebraic BF16! ---
        e(f"^fast_{sp}:")
        # Read 32-bit LSB-first window at cur_bp: win = (w0 >> bof) | ((w1 << 1) << (31 - bof))!
        # Wait: when bof == 0, (w1 << 1) << 31 == 0! So `(w0 >> bof) | ((w1 << 1) << (31 - bof))` is
        # 100% branchless exact for ALL bof in 0..31!! (Let's verify: bof=0 -> w0 | (w1<<32=0) = w0;
        # bof=1 -> (w0>>1) | (w1<<31); bof=31 -> (w0>>31) | (w1<<1)!)
        e(f"  %f_bo0_{sp} = lshl {cur_bp}, %c_n3")
        e(f"  %f_bo_{sp} = and %f_bo0_{sp}, %c_n4")
        e(f"  %f_dj0_{sp} = add.address-index.immediate %f_bo_{sp}, 0")
        e(f"  %f_dj1_{sp} = add.address-index.immediate %f_bo_{sp}, 4")
        e(f"  %f_w0_{sp} = lda.i32.index %s1_p, %f_dj0_{sp}")
        e(f"  %f_w1_{sp} = lda.i32.index %s1_p, %f_dj1_{sp}")
        e(f"  %f_bof_{sp} = and {cur_bp}, %c_m31")
        e(f"  %f_nbof_{sp} = sub %c_0, %f_bof_{sp}")
        e(f"  %f_lsh_{sp} = sub %c_m31, %f_bof_{sp}")
        e(f"  %f_lo_{sp} = lshl %f_w0_{sp}, %f_nbof_{sp}")
        e(f"  %f_w1s_{sp} = lshl %f_w1_{sp}, %c_1")
        e(f"  %f_hi_{sp} = lshl %f_w1s_{sp}, %f_lsh_{sp}")
        e(f"  %f_win0_{sp} = or %f_lo_{sp}, %f_hi_{sp}")

        # e0 transition (nb <= 10, so nb0 + nb1 <= 20 <= 32 -> 1 window covers BOTH!)
        e(f"  %f_nb0a_{sp} = lshl {cur_e0}, %c_n10")
        e(f"  %f_nb0_{sp} = and %f_nb0a_{sp}, %c_m15")
        e(f"  %f_mk0a_{sp} = lshl {cur_e0}, %c_n14")
        e(f"  %f_mk0_{sp} = and %f_mk0a_{sp}, %c_m511")
        e(f"  %f_kv0_{sp} = and %f_win0_{sp}, %f_mk0_{sp}")
        e(f"  %f_b0_{sp} = and {cur_e0}, %c_m1023")
        e(f"  %f_st0_{sp} = add.nc %f_b0_{sp}, %f_kv0_{sp}")
        e(f"  %f_off0_{sp} = lshl %f_st0_{sp}, %c_2")
        e(f"  %f_djl0_{sp} = mov.address-index %f_off0_{sp}")
        e(f"  %f_e0n_{sp} = lda.i32.index %lut_base, %f_djl0_{sp}")

        # e1 transition
        e(f"  %f_nnb0_{sp} = sub %c_0, %f_nb0_{sp}")
        e(f"  %f_win1_{sp} = lshl %f_win0_{sp}, %f_nnb0_{sp}")
        e(f"  %f_nb1a_{sp} = lshl {cur_e1}, %c_n10")
        e(f"  %f_nb1_{sp} = and %f_nb1a_{sp}, %c_m15")
        e(f"  %f_mk1a_{sp} = lshl {cur_e1}, %c_n14")
        e(f"  %f_mk1_{sp} = and %f_mk1a_{sp}, %c_m511")
        e(f"  %f_kv1_{sp} = and %f_win1_{sp}, %f_mk1_{sp}")
        e(f"  %f_b1_{sp} = and {cur_e1}, %c_m1023")
        e(f"  %f_st1_{sp} = add.nc %f_b1_{sp}, %f_kv1_{sp}")
        e(f"  %f_off1_{sp} = lshl %f_st1_{sp}, %c_2")
        e(f"  %f_djl1_{sp} = mov.address-index %f_off1_{sp}")
        e(f"  %f_e1n_{sp} = lda.i32.index %lut_base, %f_djl1_{sp}")

        e(f"  %f_nb01_{sp} = add.nc %f_nb0_{sp}, %f_nb1_{sp}")
        e(f"  %f_bpn_{sp} = add.nc {cur_bp}, %f_nb01_{sp}")

        # Algebraic BF16 assembly overlapped with 7-cycle f_e0n/f_e1n loads!
        # sym = (e >> 24) & 0x3F -> (e >> 19) & 0x7E0 == sym << 5 == ((de+9)<<7) | (m2<<5)!
        # ((b_m9 << 7) + (sym << 5)) & 0x7FE0 == (((b + de) & 0xFF) << 7) | (m2 << 5)!
        e(f"  %f_bm9s7_{sp} = vextract.32.imm %vmeta, 15")
        e(f"  %f_m7e0_{sp} = mov.i32 2016")
        e(f"  %f_m7fe0_{sp} = mov.i32 32736")
        e(f"  %f_m32_{sp} = mova.i32 32")
        e(f"  %f_10_{sp} = mova.i32 10")
        hs = []
        for ph, ej in enumerate((cur_e0, cur_e1)):
            sh_s6 = (sp * 2 + ph) * 6
            if sh_s6 == 0:
                a_r = "%q24"
            else:
                e(f"  %f_sh_{sp}_{ph} = mova.i32 {-sh_s6}")
                e(f"  %f_a_{sp}_{ph} = lshl %q24, %f_sh_{sp}_{ph}")
                a_r = f"%f_a_{sp}_{ph}"
            e(f"  %f_sy_{sp}_{ph} = lshl {ej}, %c_n19")
            e(f"  %f_s5_{sp}_{ph} = and %f_sy_{sp}_{ph}, %f_m7e0_{sp}")
            e(f"  %f_em0_{sp}_{ph} = add.nc %f_bm9s7_{sp}, %f_s5_{sp}_{ph}")
            e(f"  %f_em_{sp}_{ph} = and %f_em0_{sp}_{ph}, %f_m7fe0_{sp}")
            e(f"  %f_sg0_{sp}_{ph} = and {a_r}, %f_m32_{sp}")
            e(f"  %f_sg_{sp}_{ph} = lshl %f_sg0_{sp}_{ph}, %f_10_{sp}")
            e(f"  %f_m5_{sp}_{ph} = and {a_r}, %c_m31")
            e(f"  %f_h0_{sp}_{ph} = or %f_sg_{sp}_{ph}, %f_em_{sp}_{ph}")
            e(f"  %f_h_{sp}_{ph} = or %f_h0_{sp}_{ph}, %f_m5_{sp}_{ph}")
            hs.append(f"%f_h_{sp}_{ph}")
        e(
            f"  low.br ^join_{sp}(%f_bpn_{sp}: reg<aie2p.er>, %f_e0n_{sp}: reg<aie2p.er>, "
            f"%f_e1n_{sp}: reg<aie2p.er>, {hs[0]}: reg<aie2p.er>, {hs[1]}: reg<aie2p.er>)"
        )

        # --- COLD ESCAPE PATH: reads 10-bit LSB escapes BEFORE tANS transitions! ---
        e(f"^esc_{sp}:")
        e(f"  %s_bu8_{sp} = vextract.32.imm %vmeta, 14")
        e(f"  %s_c5_{sp} = mova.i32 5")
        e(f"  %s_c7_{sp} = mova.i32 7")
        e(f"  %s_c10_{sp} = mova.i32 10")
        e(f"  %s_n2_{sp} = mova.i32 -2")
        e(f"  %s_n24_{sp} = mova.i32 -24")
        e(f"  %s_m3_{sp} = mova.i32 3")
        e(f"  %s_m32_{sp} = mova.i32 32")
        e(f"  %s_m63_{sp} = mova.i32 63")
        e(f"  %s_m255_{sp} = mova.i32 255")

        ebp = cur_bp
        ehs = []
        for ph, ej in enumerate((cur_e0, cur_e1)):
            e(f"  %eb_{sp}_{ph} = lshl {ej}, %c_n31")
            e(f"  low.cond_br %eb_{sp}_{ph}, ^ec_y_{sp}_{ph}, ^ec_n_{sp}_{ph} : reg<aie2p.er>")
            e(f"^ec_y_{sp}_{ph}:")
            e(f"  %ey_bo0_{sp}_{ph} = lshl {ebp}, %c_n3")
            e(f"  %ey_bo_{sp}_{ph} = and %ey_bo0_{sp}_{ph}, %c_n4")
            e(f"  %ey_dj0_{sp}_{ph} = add.address-index.immediate %ey_bo_{sp}_{ph}, 0")
            e(f"  %ey_dj1_{sp}_{ph} = add.address-index.immediate %ey_bo_{sp}_{ph}, 4")
            e(f"  %ey_w0_{sp}_{ph} = lda.i32.index %s1_p, %ey_dj0_{sp}_{ph}")
            e(f"  %ey_w1_{sp}_{ph} = lda.i32.index %s1_p, %ey_dj1_{sp}_{ph}")
            e(f"  %ey_bof_{sp}_{ph} = and {ebp}, %c_m31")
            e(f"  %ey_nbof_{sp}_{ph} = sub %c_0, %ey_bof_{sp}_{ph}")
            e(f"  %ey_lsh_{sp}_{ph} = sub %c_m31, %ey_bof_{sp}_{ph}")
            e(f"  %ey_lo_{sp}_{ph} = lshl %ey_w0_{sp}_{ph}, %ey_nbof_{sp}_{ph}")
            e(f"  %ey_w1s_{sp}_{ph} = lshl %ey_w1_{sp}_{ph}, %c_1")
            e(f"  %ey_hi_{sp}_{ph} = lshl %ey_w1s_{sp}_{ph}, %ey_lsh_{sp}_{ph}")
            e(f"  %ey_win_{sp}_{ph} = or %ey_lo_{sp}_{ph}, %ey_hi_{sp}_{ph}")
            e(f"  %ey_r10_{sp}_{ph} = and %ey_win_{sp}_{ph}, %c_m1023")
            e(f"  %ey_de_{sp}_{ph} = lshl %ey_r10_{sp}_{ph}, %s_n2_{sp}")
            e(f"  %ey_m2_{sp}_{ph} = and %ey_r10_{sp}_{ph}, %s_m3_{sp}")
            e(f"  %ey_bpn_{sp}_{ph} = add.nc.immediate {ebp}, 10")
            e(f"  low.br ^ec_j_{sp}_{ph}(%ey_bpn_{sp}_{ph}: reg<aie2p.er>, %ey_de_{sp}_{ph}: reg<aie2p.er>, %ey_m2_{sp}_{ph}: reg<aie2p.er>)")

            e(f"^ec_n_{sp}_{ph}:")
            e(f"  %en_s0_{sp}_{ph} = lshl {ej}, %s_n24_{sp}")
            e(f"  %en_sym_{sp}_{ph} = and %en_s0_{sp}_{ph}, %s_m63_{sp}")
            e(f"  %en_de0_{sp}_{ph} = lshl %en_sym_{sp}_{ph}, %s_n2_{sp}")
            e(f"  %en_de_{sp}_{ph} = add.nc.immediate %en_de0_{sp}_{ph}, -9")
            e(f"  %en_m2_{sp}_{ph} = and %en_sym_{sp}_{ph}, %s_m3_{sp}")
            e(f"  low.br ^ec_j_{sp}_{ph}({ebp}: reg<aie2p.er>, %en_de_{sp}_{ph}: reg<aie2p.er>, %en_m2_{sp}_{ph}: reg<aie2p.er>)")

            e(f"^ec_j_{sp}_{ph}(%ej_bp_{sp}_{ph}: reg<aie2p.er>, %ej_de_{sp}_{ph}: reg<aie2p.er>, %ej_m2_{sp}_{ph}: reg<aie2p.er>):")
            sh_s6 = (sp * 2 + ph) * 6
            if sh_s6 == 0:
                a_r = "%q24"
            else:
                e(f"  %ej_sh_{sp}_{ph} = mova.i32 {-sh_s6}")
                e(f"  %ej_a_{sp}_{ph} = lshl %q24, %ej_sh_{sp}_{ph}")
                a_r = f"%ej_a_{sp}_{ph}"
            e(f"  %ej_exp0_{sp}_{ph} = add.nc %s_bu8_{sp}, %ej_de_{sp}_{ph}")
            e(f"  %ej_exp_{sp}_{ph} = and %ej_exp0_{sp}_{ph}, %s_m255_{sp}")
            e(f"  %ej_es_{sp}_{ph} = lshl %ej_exp_{sp}_{ph}, %s_c7_{sp}")
            e(f"  %ej_m2s_{sp}_{ph} = lshl %ej_m2_{sp}_{ph}, %s_c5_{sp}")
            e(f"  %ej_sg0_{sp}_{ph} = and {a_r}, %s_m32_{sp}")
            e(f"  %ej_sg_{sp}_{ph} = lshl %ej_sg0_{sp}_{ph}, %s_c10_{sp}")
            e(f"  %ej_m5_{sp}_{ph} = and {a_r}, %c_m31")
            e(f"  %ej_h1_{sp}_{ph} = or %ej_sg_{sp}_{ph}, %ej_es_{sp}_{ph}")
            e(f"  %ej_h2_{sp}_{ph} = or %ej_m2s_{sp}_{ph}, %ej_m5_{sp}_{ph}")
            e(f"  %ej_h_{sp}_{ph} = or %ej_h1_{sp}_{ph}, %ej_h2_{sp}_{ph}")
            ebp = f"%ej_bp_{sp}_{ph}"
            ehs.append(f"%ej_h_{sp}_{ph}")

        # Now do tANS transitions AFTER escapes!
        e(f"  %s_bo0_{sp} = lshl {ebp}, %c_n3")
        e(f"  %s_bo_{sp} = and %s_bo0_{sp}, %c_n4")
        e(f"  %s_dj0_{sp} = add.address-index.immediate %s_bo_{sp}, 0")
        e(f"  %s_dj1_{sp} = add.address-index.immediate %s_bo_{sp}, 4")
        e(f"  %s_w0_{sp} = lda.i32.index %s1_p, %s_dj0_{sp}")
        e(f"  %s_w1_{sp} = lda.i32.index %s1_p, %s_dj1_{sp}")
        e(f"  %s_bof_{sp} = and {ebp}, %c_m31")
        e(f"  %s_nbof_{sp} = sub %c_0, %s_bof_{sp}")
        e(f"  %s_lsh_{sp} = sub %c_m31, %s_bof_{sp}")
        e(f"  %s_lo_{sp} = lshl %s_w0_{sp}, %s_nbof_{sp}")
        e(f"  %s_w1s_{sp} = lshl %s_w1_{sp}, %c_1")
        e(f"  %s_hi_{sp} = lshl %s_w1s_{sp}, %s_lsh_{sp}")
        e(f"  %s_win0_{sp} = or %s_lo_{sp}, %s_hi_{sp}")

        e(f"  %s_nb0a_{sp} = lshl {cur_e0}, %c_n10")
        e(f"  %s_nb0_{sp} = and %s_nb0a_{sp}, %c_m15")
        e(f"  %s_mk0a_{sp} = lshl {cur_e0}, %c_n14")
        e(f"  %s_mk0_{sp} = and %s_mk0a_{sp}, %c_m511")
        e(f"  %s_kv0_{sp} = and %s_win0_{sp}, %s_mk0_{sp}")
        e(f"  %s_b0_{sp} = and {cur_e0}, %c_m1023")
        e(f"  %s_st0_{sp} = add.nc %s_b0_{sp}, %s_kv0_{sp}")
        e(f"  %s_off0_{sp} = lshl %s_st0_{sp}, %c_2")
        e(f"  %s_djl0_{sp} = mov.address-index %s_off0_{sp}")
        e(f"  %s_e0n_{sp} = lda.i32.index %lut_base, %s_djl0_{sp}")

        e(f"  %s_nnb0_{sp} = sub %c_0, %s_nb0_{sp}")
        e(f"  %s_win1_{sp} = lshl %s_win0_{sp}, %s_nnb0_{sp}")
        e(f"  %s_nb1a_{sp} = lshl {cur_e1}, %c_n10")
        e(f"  %s_nb1_{sp} = and %s_nb1a_{sp}, %c_m15")
        e(f"  %s_mk1a_{sp} = lshl {cur_e1}, %c_n14")
        e(f"  %s_mk1_{sp} = and %s_mk1a_{sp}, %c_m511")
        e(f"  %s_kv1_{sp} = and %s_win1_{sp}, %s_mk1_{sp}")
        e(f"  %s_b1_{sp} = and {cur_e1}, %c_m1023")
        e(f"  %s_st1_{sp} = add.nc %s_b1_{sp}, %s_kv1_{sp}")
        e(f"  %s_off1_{sp} = lshl %s_st1_{sp}, %c_2")
        e(f"  %s_djl1_{sp} = mov.address-index %s_off1_{sp}")
        e(f"  %s_e1n_{sp} = lda.i32.index %lut_base, %s_djl1_{sp}")

        e(f"  %s_nb01_{sp} = add.nc %s_nb0_{sp}, %s_nb1_{sp}")
        e(f"  %s_bpn_{sp} = add.nc {ebp}, %s_nb01_{sp}")
        e(
            f"  low.br ^join_{sp}(%s_bpn_{sp}: reg<aie2p.er>, %s_e0n_{sp}: reg<aie2p.er>, "
            f"%s_e1n_{sp}: reg<aie2p.er>, {ehs[0]}: reg<aie2p.er>, {ehs[1]}: reg<aie2p.er>)"
        )

        # Join fast/esc -> store 2 BF16 weights to bf16_tile[s*128 + lane*16 + col*2]!
        e(
            f"^join_{sp}(%j_bp_{sp}: reg<aie2p.er>, %j_e0_{sp}: reg<aie2p.er>, "
            f"%j_e1_{sp}: reg<aie2p.er>, %j_h0_{sp}: reg<aie2p.er>, %j_h1_{sp}: reg<aie2p.er>):"
        )
        e(f"  st.s16 %j_h0_{sp}, {cur_bfp}, 0")
        e(f"  %bfp_m_{sp} = padda.modifier {cur_bfp}, %m128")
        e(f"  st.s16 %j_h1_{sp}, %bfp_m_{sp}, 0")
        e(f"  %bfp_n_{sp} = padda.modifier %bfp_m_{sp}, %m128")
        cur_bp, cur_e0, cur_e1, cur_bfp = f"%j_bp_{sp}", f"%j_e0_{sp}", f"%j_e1_{sp}", f"%bfp_n_{sp}"

    e("  %rem_n = add.nc.immediate %rem, -1")
    e("  low.cond_br %rem_n, ^q_cont, ^q_done : reg<aie2p.er>")
    e("^q_cont:")
    e(
        f"  low.br ^q_loop(%rem_n: reg<aie2p.er>, {cur_bp}: reg<aie2p.er>, "
        f"{cur_e0}: reg<aie2p.er>, {cur_e1}: reg<aie2p.er>, {cur_bfp}: reg<aie2p.ep>, %vq_n: reg<aie2p.vec256 x2>)"
    )
    e("^q_done:")
    e("  return")
    e("}")


def _emit_dwz_bf16_to_bfp8_uk(lines: list[str], core_sym: str, fn_name: str) -> None:
    """Hardware `vconv.fp32.bf16` + `vst.push.bfp16ebs8.from.fp32` for 48 steps x 64 BF16 = 3,456 B!

    Loops 6 times x 8 steps (= 6 x 576 B = 3,456 B exact!), emitting directly into native
    4K dense `[8_r, 9_B]` BFP16EBS8 blocks with ZERO transpose!
    """
    e = lines.append
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%bf16_tile: reg<aie2p.ep>, %out_base: reg<aie2p.ep>, %out_slot_off: reg<aie2p.er>) asm {"
    )
    e("  set.rounding 12")
    e("  %m_os = mov.modifier %out_slot_off")
    e("  %out_p0 = padda.modifier %out_base, %m_os")
    e("  %m128 = mova.modifier 128")
    e("  %c_576 = mov.i32 576")
    e("  %m576 = mov.modifier %c_576")
    e("  %n6 = mova.i32 6")
    e("  low.br ^b_loop(%n6: reg<aie2p.er>, %bf16_tile: reg<aie2p.ep>, %out_p0: reg<aie2p.ep>)")
    e("^b_loop(%rem: reg<aie2p.er>, %bp: reg<aie2p.ep>, %op_base: reg<aie2p.ep>):")
    e("  %op_cp = copy %op_base : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %op_i = mov.store-fifo.pointer %op_cp")
    e("  %opos_i = mova.fifo.store.position 0")
    fp, pp, posp, cur_bp = None, "%op_i", "%opos_i", "%bp"
    for i in range(8):
        e(f"  %vb0_{i} = vlda.512.bf16x32 {cur_bp}, 0")
        e(f"  %vb1_{i} = vldb.512.bf16x32 {cur_bp}, 64")
        e(f"  %ac0_{i} = vconv.fp32.bf16 %vb0_{i}")
        e(f"  %ac1_{i} = vconv.fp32.bf16 %vb1_{i}")
        e(f"  %ac64_{i} = concat(%ac0_{i}, %ac1_{i}) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
        if fp is None:
            e(f"  %pf_{i}, %pp_{i}, %ppos_{i} = vst.push.bfp16ebs8.from.fp32.empty %ac64_{i}, {pp}, {posp}")
        else:
            e(f"  %pf_{i}, %pp_{i}, %ppos_{i} = vst.push.bfp16ebs8.from.fp32 {fp}, %ac64_{i}, {pp}, {posp}")
        fp, pp, posp = f"%pf_{i}", f"%pp_{i}", f"%ppos_{i}"
        e(f"  %bp_{i + 1} = padda.modifier {cur_bp}, %m128")
        cur_bp = f"%bp_{i + 1}"
    e(f"  %pff, %ppf, %pposf = vst.flush.512 {fp}, {pp}, {posp}")
    e("  %op_n = padda.modifier %op_base, %m576")
    e("  %rem_n = add.nc.immediate %rem, -1")
    e("  low.cond_br %rem_n, ^b_cont, ^b_done : reg<aie2p.er>")
    e("^b_cont:")
    e(f"  low.br ^b_loop(%rem_n: reg<aie2p.er>, {cur_bp}: reg<aie2p.ep>, %op_n: reg<aie2p.ep>)")
    e("^b_done:")
    e("  return")
    e("}")


def _emit_copy_3456_uk(lines: list[str], core_sym: str, fn_name: str) -> None:
    """Fast 64 B/cycle neighbor-SRAM copy of 3,456 B (54 x 64 B)."""
    e = lines.append
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%src: reg<aie2p.ep>, %dst: reg<aie2p.ep>, %dst_off: reg<aie2p.er>) asm {"
    )
    e("  %dm = mov.modifier %dst_off")
    e("  %dp0 = padda.modifier %dst, %dm")
    e("  %m64 = mova.modifier 64")
    e("  %cnt = mova.i32 54")
    e("  low.br ^cloop(%src: reg<aie2p.ep>, %dp0: reg<aie2p.ep>, %cnt: reg<aie2p.er>)")
    e("^cloop(%sp: reg<aie2p.ep>, %dp: reg<aie2p.ep>, %rem: reg<aie2p.er>):")
    e("  %v0 = vlda.512.i32x16 %sp, 0")
    e("  vst.512.i32x16 %v0, %dp, 0")
    e("  %spn = padda.modifier %sp, %m64")
    e("  %dpn = padda.modifier %dp, %m64")
    e("  %remn = add.nc.immediate %rem, -1")
    e("  low.cond_br %remn, ^ccont, ^cdone : reg<aie2p.er>")
    e("^ccont:")
    e("  low.br ^cloop(%spn: reg<aie2p.ep>, %dpn: reg<aie2p.ep>, %remn: reg<aie2p.er>)")
    e("^cdone:")
    e("  return")
    e("}")


def generate_dwz48_vliw_loom(kernel_name: str = "nc16_v7_dwz48_dense_vliw") -> str:
    lut_i32 = DWZ_LUT_BYTES // 4         # 1,024
    in_i32 = DWZ_PKT_IN_BYTES // 4       # 2,384
    out_i32 = DWZ_PKT_OUT_BYTES // 4     # 864
    tlut = f"tile<{lut_i32}xi32>"
    tin = f"tile<{in_i32}xi32>"
    tout = f"tile<{out_i32}xi32>"
    pair_pkts = 2 * DWZ_WAVES_PER_DISPATCH  # 16

    lines: list[str] = []
    e = lines.append
    e("// 32-core AIE2P bit-exact VLIW DWZ48 (N=3072, K=4096|12288, escapes + SHIFT_COL) -> BFP16EBS8")
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")
    _emit_dwz_dec_col_lane_uk(lines, "tile", "dwz_dec_cl")
    e("")
    _emit_dwz_bf16_to_bfp8_uk(lines, "tile", "dwz_bf16_to_bfp8")
    e("")
    _emit_copy_3456_uk(lines, "tile", "copy_3456")
    e("")

    e(f"func.def inline @dwz_lut_ing(%src: buffer, %dst: channel<{tlut}>) {{")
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
        f"func.def inline @dwz_lut_dist4(%src: channel<{tlut}>, "
        f"%d0: channel<{tlut}>, %d1: channel<{tlut}>, %d2: channel<{tlut}>, %d3: channel<{tlut}>) {{"
    )
    e(f"  %r, %sv = channel.acquire %src : channel<{tlut}> -> (read<{tlut}>, view<{lut_i32}xi32>)")
    e(f"  %r0, %r1, %r2, %r3 = channel.fanout %r : read<{tlut}> -> (read<{tlut}>, read<{tlut}>, read<{tlut}>, read<{tlut}>)")
    for i in range(4):
        e(f"  %w{i}, %v{i} = channel.reserve %d{i} : channel<{tlut}> -> (write<{tlut}>, view<{lut_i32}xi32>)")
    for i in range(4):
        e(f"  channel.copy %r{i} -> %w{i} : read<{tlut}>, write<{tlut}>")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @dwz_in_ing_1(%src: buffer, %base: offset, %dst: channel<{tin}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {pair_pkts} : index")
    e(f"  %step = index.constant {DWZ_PKT_IN_BYTES} : offset")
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
        f"func.def inline @dwz_in_ing_seq2(%s0: buffer, %b0: offset, %d0: channel<{tin}>, "
        f"%s1: buffer, %b1: offset, %d1: channel<{tin}>) {{"
    )
    e(f"  func.call @dwz_in_ing_1(%s0, %b0, %d0) : (buffer, offset, channel<{tin}>)")
    e(f"  func.call @dwz_in_ing_1(%s1, %b1, %d1) : (buffer, offset, channel<{tin}>)")
    e("  func.return")
    e("}")
    e("")

    e(f"func.def inline @dwz_in_fwd(%src: channel<{tin}>, %dst: channel<{tin}>) {{")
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

    e(f"func.def inline @dwz_out_fwd(%src: channel<{tout}>, %dst: channel<{tout}>) {{")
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

    e(f"func.def inline @dwz_out_egr_pair(%src: channel<{tout}>, %dst: buffer, %base: offset) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {pair_pkts} : index")
    e(f"  %step = index.constant {DWZ_PKT_OUT_BYTES} : offset")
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
    e(f"  %cap_in = index.constant {pair_pkts} : index")
    e(f"  %sz_lut = index.constant {DWZ_LUT_BYTES} : offset")
    e(f"  %sz_in_mt = index.constant {pair_pkts * DWZ_PKT_IN_BYTES} : offset")
    e(f"  %sz_in2 = index.constant {2 * DWZ_PKT_IN_BYTES} : offset")
    e(f"  %sz_out1 = index.constant {DWZ_PKT_OUT_BYTES} : offset")
    e(f"  %sz_out2 = index.constant {2 * DWZ_PKT_OUT_BYTES} : offset")
    e(f"  %sz_bf16 = index.constant {DWZ_BF16_TILE_BYTES} : offset")
    e("  %sz8 = index.constant 8 : offset")

    for col in range(8):
        e(f"  %mtp_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_lut_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_lut : buffer")
        e(f"  %mt_lutv_{col} = buffer.view %mt_lut_{col}[%o] : buffer -> view<1x{lut_i32}xi32>")
        e(f"  %mt_lutch_{col} = channel.bind<fifo> %mt_lutv_{col}, %cap1 : view<1x{lut_i32}xi32>, index -> channel<{tlut}>")
        for p in range(2):
            pid = col * 2 + p
            e(f"  %mt_i_{pid} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_in_mt : buffer")
            e(f"  %mt_iv_{pid} = buffer.view %mt_i_{pid}[%o] : buffer -> view<{pair_pkts}x{in_i32}xi32>")
            e(f"  %mt_ich_{pid} = channel.bind<fifo> %mt_iv_{pid}, %cap_in : view<{pair_pkts}x{in_i32}xi32>, index -> channel<{tin}>")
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
            e(f"  %bf_{cid} = buffer.alloca<workgroup> pool(%pool_{cid}) align(64) %sz_bf16 : buffer")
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

    pair_in_bytes = pair_pkts * DWZ_PKT_IN_BYTES
    pair_out_bytes = pair_pkts * DWZ_PKT_OUT_BYTES
    for col in range(8):
        c0, c1, c2, c3 = col * 4, col * 4 + 1, col * 4 + 2, col * 4 + 3
        p0, p1 = col * 2, col * 2 + 1
        e(f"  %inoff_{col} = index.constant {col * pair_in_bytes} : offset")
        e(f"  %outoff_{p0} = index.constant {p0 * pair_out_bytes} : offset")
        e(f"  %outoff_{p1} = index.constant {p1 * pair_out_bytes} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @dwz_lut_ing(%lg, %mt_lutch_{col}) : (buffer, channel<{tlut}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @dwz_lut_dist4(%mt_lutch_{col}, %lch_{c0}, %lch_{c1}, %lch_{c2}, %lch_{c3}) : (channel<{tlut}>, channel<{tlut}>, channel<{tlut}>, channel<{tlut}>, channel<{tlut}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @dwz_in_ing_seq2(%s0g, %inoff_{col}, %mt_ich_{p0}, %s1g, %inoff_{col}, %mt_ich_{p1}) : (buffer, offset, channel<{tin}>, buffer, offset, channel<{tin}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @dwz_in_fwd(%mt_ich_{p0}, %ich_{c0}) : (channel<{tin}>, channel<{tin}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @dwz_in_fwd(%mt_ich_{p1}, %ich_{c2}) : (channel<{tin}>, channel<{tin}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @dwz_out_fwd(%och_{c0}, %mt_och_{p0}) : (channel<{tout}>, channel<{tout}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @dwz_out_fwd(%och_{c2}, %mt_och_{p1}) : (channel<{tout}>, channel<{tout}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @dwz_out_egr_pair(%mt_och_{p0}, %og, %outoff_{p0}) : (channel<{tout}>, buffer, offset) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @dwz_out_egr_pair(%mt_och_{p1}, %og, %outoff_{p1}) : (channel<{tout}>, buffer, offset) }}")

    for col in range(8):
        for r in range(4):
            cid = col * 4 + r
            is_ev = (r & 1) == 0
            ev_cid = cid if is_ev else cid - 1
            od_cid = cid + 1
            in_buf = f"%il_{ev_cid}"
            in_slot = "%i_0" if is_ev else "%i_in1"
            e(f"  pipeline.strand workers([{col}, {2 + r}], [1, 1], [1, 1]) {{")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c8 = index.constant 8 : index")
            e(f"    %cw = index.constant {DWZ_WAVES_PER_DISPATCH} : index")
            e("    %i_0 = scalar.constant 0 : i32")
            e(f"    %i_op1 = scalar.constant {DWZ_PKT_OUT_BYTES} : i32")
            e(f"    %i_in1 = scalar.constant {DWZ_PKT_IN_BYTES} : i32")
            e(f"    %lr, %lv = channel.acquire %lch_{cid} : channel<{tlut}> -> (read<{tlut}>, view<{lut_i32}xi32>)")
            e("    scf.for %w = [%c0 to %cw step %c1] {")
            if is_ev:
                e(f"      %ire, %ive = channel.acquire %ich_{cid} : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
                e(f"      %iro, %ivo = channel.acquire %ich_{cid} : channel<{tin}> -> (read<{tin}>, view<{in_i32}xi32>)")
                e(f"      %irw, %irv = channel.reserve %irch_{od_cid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("      channel.publish %irw : write<tile<1xi32>>")
                e(f"      %owe, %ove = channel.reserve %och_{cid} : channel<{tout}> -> (write<{tout}>, view<{out_i32}xi32>)")
            else:
                e(f"      %irr, %irv = channel.acquire %irch_{cid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("      channel.release %irr : read<tile<1xi32>>")

            e("      scf.for %kc = [%c0 to %c8 step %c1] {")
            e("        %kc_i32 = index.cast %kc : index to i32")
            e("        scf.for %ln = [%c0 to %c8 step %c1] {")
            e("          %ln_i32 = index.cast %ln : index to i32")
            e(f"          low.invoke @dwz_dec_cl(%ll_{cid}, {in_buf}, {in_slot}, %bf_{cid}, %kc_i32, %ln_i32) : (buffer, buffer, i32, buffer, i32, i32)")
            e("        }")
            e("      }")
            e(f"      low.invoke @dwz_bf16_to_bfp8(%bf_{cid}, %ol_{cid}, %i_0) : (buffer, buffer, i32)")

            if is_ev:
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


def compile_dwz48_vliw(
    out_dir: pathlib.Path,
    loom_compile: str = LOOM_COMPILE_DEFAULT,
    kernel_name: str = "nc16_v7_dwz48_dense_vliw",
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    loom_path = out_dir / f"{kernel_name}.loom"
    xdna_path = out_dir / f"{kernel_name}.xdna"
    rep_path = out_dir / f"{kernel_name}.report.json"
    loom_path.write_text(generate_dwz48_vliw_loom(kernel_name))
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
    args = ap.parse_args()
    rep = compile_dwz48_vliw(args.out_dir, args.loom_compile)
    sched = rep.get("schedule", {})
    alloc = rep.get("allocation", {})
    em = rep.get("emission", {})
    p0 = rep["pipeline_plans"][0]
    fns = {}
    for f in p0["placed_functions"]:
        b = f["function"].split("_spec")[0]
        if b not in fns:
            fns[b] = f
    dec_stored = fns["dwz_dec_cl"]["stored_packet_count"]
    bfp8_stored = fns["dwz_bf16_to_bfp8"]["stored_packet_count"]
    bmin, bmax = {}, {}
    bname = {}
    for row in rep["schedule_band_rows"]["rows"]:
        if "dwz_dec_cl" not in row["function"]:
            continue
        b = row["block_index"]
        idx = row["first_packet_index"]
        bname[b] = row["block"]
        bmin[b] = min(bmin.get(b, idx), idx)
        bmax[b] = max(bmax.get(b, idx), idx)
    bsz = {b: bmax[b] - bmin[b] + 1 for b in sorted(bmin)}
    ratio = dec_stored / max(1, sum(bsz.values()))
    fast_iter_b = sum(
        bsz[b] for b in bsz if bname[b] in ("q_loop", "fast_0", "join_0", "fast_1", "join_1", "q_cont")
    )
    pro_epi_b = sum(bsz[b] for b in bsz if b == 0 or bname[b] == "q_done")
    dyn_cl = (pro_epi_b + 12 * fast_iter_b) * ratio  # 48 weights per (col, lane)
    cyc_pkt = 64 * dyn_cl + bfp8_stored + 140        # 3,072 weights per packet
    cyc_disp = DWZ_WAVES_PER_DISPATCH * cyc_pkt      # 256 K cols x 3072 N = 786,432 weights
    ms_disp = cyc_disp / 1.80e6
    ms_3072x4096 = 16 * ms_disp
    cyc_wt = cyc_pkt / 3072.0
    print(
        f"[OK] nc16_v7_dwz48_dense_vliw: haz={sched.get('hazard_gap_count')} "
        f"spill={alloc.get('spill_count')} ({alloc.get('materialized_spill_storage_bytes')} B) "
        f"inst={em.get('instruction_count')} coiss={em.get('coissued_instruction_count')} "
        f"({100.0 * em.get('coissued_instruction_count', 0) / max(1, em.get('instruction_count', 1)):.1f}%) "
        f"dec_stored={dec_stored} dyn_cl={dyn_cl:.0f} ({cyc_wt:.2f} cyc/wt) "
        f"max_code={p0['maximum_worker_code_byte_count']}B max_sram={p0['maximum_tile_local_memory_byte_count']}B "
        f"| modeled 3072x4096 (16 disp): {ms_3072x4096:.3f} ms ({ms_disp:.3f} ms/disp @ 1.80 GHz)"
    )


if __name__ == "__main__":
    main()
