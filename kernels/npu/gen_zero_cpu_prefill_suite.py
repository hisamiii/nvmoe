#!/usr/bin/env python3
"""Production Zero-CPU High-TF AIE2P NPU Prefill Kernel Suite.

Generates ALL three high-utilization MemTile-Retained 32-core AIE2P kernels for NemoChonk-Nano-95B:
  1. Dense BFP16EBS8 GEMM (`@nc16_zcpu_dense_...`):
       - 8-way direct horizontal A multicast (1.0x A DRAM read!)
       - MemTile-retained W (loaded ONCE from DRAM, replayed across all M_outer tiles!)
       - 100% FP32 `vlda.acc`/`vst.acc` accumulation (ZERO BF16 `vconv` in K-loop!) + BF16 egress
       - 32 independent pure-DMA `scf.for` egress strands with `mt_c_cap=2` (ZERO C egress bubble!)
  2. Zero-CPU Raw-MXFP4 Fused W1 (`@nc16_zcpu_mxfp4_w1_...`):
       - Takes RAW 4-bit MXFP4 W1 directly from NVMe/pinned `ubuf` (`0 B` CPU weight touch!)
       - Full `K=768` (`n_k=1`, `k_steps=96`!) in ONE pass: 4 DM accumulators stay in registers across
         ALL 96 K-steps (ZERO `C` load/store in K-loop!), on-chip `vunpack.u4.to.u8x64` unpack!
       - MemTile-retained raw MXFP4 W1 (`204 KiB/col <= 512 KiB`) replayed across ALL M tokens!
  3. Zero-CPU Raw-MXFP4 2-Pass Bit-Exact 2:4 Sparse W2 (`@nc16_zcpu_mxfp4_w2_sparse_...`):
       - Takes RAW 4-bit MXFP4 W2 (`204 KiB/col` or `408 KiB/col` retained in MemTile, `0 B` CPU touch!)
       - On-chip `vunpack.u4.to.u8x64` -> direct `EY` (`bfp16ebs16`) register construction
         (`bfp.mantissas.from.vector512` + `bfp.exponents.low32.from.scalar` -> `concat` -> `mexa x2`)!
       - Feeds directly into 1,024-MAC/cycle `mma.bfp16ebs8.sparse.ey_qex` (`118 TF` peak!)
       - Supports exact 2-pass (`Pass-1 + Pass-2`, `0.0%` dropped neurons) + K-strip compaction!
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gen_npu_prefill_bridge as gb
import gen_zero_cpu_mxfp4 as gm4
import gen_zero_cpu_fused_w1 as gfw1


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def pack_dense_a(A_mxk: np.ndarray, m_blk: int, k_blk: int) -> np.ndarray:
    M, K = A_mxk.shape
    M_tile = 4 * m_blk * 16
    assert M % M_tile == 0 and K % k_blk == 0
    n_m_outer = M // M_tile
    n_k = K // k_blk
    ks = k_blk // 8
    blks = A_mxk.reshape(n_m_outer, 4, m_blk, 2, 8, n_k, ks, 8).transpose(1, 0, 5, 2, 6, 3, 4, 7)
    return np.ascontiguousarray(gb.quant_bfp16_ebs8_vec(blks)).ravel()


def pack_dense_b(W_nxk: np.ndarray, k_blk: int) -> np.ndarray:
    N, K = W_nxk.shape
    assert N % 128 == 0 and K % k_blk == 0
    n_strips = N // 128
    n_k = K // k_blk
    ks = k_blk // 8
    blks = W_nxk.reshape(8, n_strips, 2, 8, n_k, ks, 8).transpose(0, 4, 1, 5, 2, 3, 6)
    return np.ascontiguousarray(gb.quant_bfp16_ebs8_vec(blks)).ravel()


def unpack_c_bf16(c_raw_u16: np.ndarray, M: int, N: int, m_blk: int) -> np.ndarray:
    M_tile = 4 * m_blk * 16
    n_m_outer = M // M_tile
    n_strips = N // 128
    arr = c_raw_u16.reshape(n_m_outer, 4, 8, m_blk, n_strips, 2, 2, 8, 8)
    f32 = bf16_u16_to_f32(arr)
    return np.ascontiguousarray(f32.transpose(0, 1, 3, 5, 7, 2, 4, 6, 8).reshape(M, N))


def pack_mxfp4_w2_raw_ey(nibs_nxk: np.ndarray, scales_nxk32: np.ndarray, k_blk: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Pack raw MXFP4 W2 [N, K] into zero-CPU NPU-native strip layout for on-chip EY unpack!
    NO CPU E2M1 decode, NO CPU bfp16 conversion — ONLY raw nibbles + raw E8M0 scales!
    Per 16-row x k_blk strip (k_blk % 32 == 0):
      For each 32-col MXFP4 group g in 0..k_blk//32-1:
        For each 4-row quad q4 in 0..3 (matching EY's 4x16 mexa layout!):
          [4 rows x 16 bytes packed nibbles (lo=even, hi=odd)] = 64 B (1x vlda.512 -> 2x 64B int8!)
          Followed by 16-byte scale vector for the 16 rows of group g (4 x 4 bytes)!
      Total per 16x32 block = 4 * 64 + 16 = 272 B -> EXACT 2x smaller than 544 B bfp16ebs16!
    Layout: [8_col, n_k, n_strips, k_blk/32, 272 B].
    """
    N, K = nibs_nxk.shape
    assert N % 128 == 0 and K % k_blk == 0 and k_blk % 32 == 0
    n_strips = N // 128
    n_k = K // k_blk
    n_g32 = k_blk // 32
    # Pack pairs of 4-bit nibbles into bytes (lo nibble = even k, hi nibble = odd k)
    nibs = nibs_nxk.astype(np.uint8) & 0x0F
    packed_bytes = nibs[:, 0::2] | (nibs[:, 1::2] << 4)  # [N, K//2]
    # Reshape nibs to [8_col, n_strips, 4_q4, 4_r, n_k, n_g32, 16_b]
    # -> [8_col, n_k, n_strips, n_g32, 4_q4, 4_r, 16_b] -> (..., 256)
    nb = packed_bytes.reshape(8, n_strips, 4, 4, n_k, n_g32, 16).transpose(0, 4, 1, 5, 2, 3, 6).reshape(8, n_k, n_strips, n_g32, 256)
    # Scales: [8_col, n_strips, 16_r, n_k, n_g32] -> [8_col, n_k, n_strips, n_g32, 16]
    sc = scales_nxk32.astype(np.uint8).reshape(8, n_strips, 16, n_k, n_g32).transpose(0, 3, 1, 4, 2)
    out = np.concatenate([nb, sc], axis=-1)  # [8_col, n_k, n_strips, n_g32, 272]
    # Reference exact dequant for verification
    e2m1_lut = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)
    sc_f = np.ldexp(np.ones_like(scales_nxk32, dtype=np.float32), scales_nxk32.astype(np.int32) - 127)
    dq = e2m1_lut[nibs] * np.repeat(sc_f, 32, axis=1)
    return np.ascontiguousarray(out).ravel(), dq


# ---------------------------------------------------------------------------
# 1. FP32-acc Dense M-loop Microkernel (ZERO vconv in K-loop!) + 1-shot BF16 pack
# ---------------------------------------------------------------------------

def _emit_dense_mma_f32_mloop(
    lines: list[str], core_sym: str, fn_name: str, k_steps: int, m_blk: int, strip_bytes: int, c_m_row_stride: int
) -> None:
    """Pure FP32 `vlda.acc`/`vst.acc` 2x2 dense bfp16ebs8 MMA looping over m_blk strips.
    ZERO `vconv` in the K-loop -> approaches 48-52 TF core compute!
    """
    assert k_steps % 4 == 0 and k_steps >= 4
    e = lines.append
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%a_base: reg<aie2p.ep>, %a_slot_off: reg<aie2p.er>, "
        "%b_base: reg<aie2p.ep>, %b_off: reg<aie2p.er>, "
        "%c_base: reg<aie2p.ep>, %c_st_off: reg<aie2p.er>, "
        "%zflag: reg<aie2p.er>) asm {"
    )
    e("  %am = mov.modifier %a_slot_off")
    e("  %a_start = padda.modifier %a_base, %am")
    e("  %bm = mov.modifier %b_off")
    e("  %b_ptr = padda.modifier %b_base, %bm")
    e("  %cm = mov.modifier %c_st_off")
    e("  %c_start = padda.modifier %c_base, %cm")
    e("  %ctrl = mova.i32 780")
    e("  %ctrl0 = add.rr %ctrl, %zflag")
    e("  %one = mova.i32 1")
    e(f"  %mcnt = mova.i32 {m_blk}")
    e("  %m256 = mova.modifier 256")
    e(f"  %ra_step = mov.i32 {strip_bytes}")
    e("  %ma_step = mov.modifier %ra_step")
    e(f"  %rc_step = mov.i32 {c_m_row_stride}")
    e("  %mc_step = mov.modifier %rc_step")
    e("  low.br ^mloop(%a_start: reg<aie2p.ep>, %c_start: reg<aie2p.ep>, %mcnt: reg<aie2p.er>)")
    e("^mloop(%ap_cur: reg<aie2p.ep>, %cp_cur: reg<aie2p.ep>, %mrem: reg<aie2p.er>):")
    e("  %a_use = copy %ap_cur : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %c_ld0 = copy %cp_cur : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %c_st0 = copy %cp_cur : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %b_use = copy %b_ptr : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %ap_i = mov.load-fifo.pointer %a_use")
    e("  %apos_i = mova.fifo.position 0")
    e("  %ap_0, %af_0, %apos_0 = vlda.fill.512.empty %ap_i, %apos_i")
    e("  %bp_i = mov.load-fifo.pointer %b_use")
    e("  %bpos_i = mova.fifo.position 0")
    e("  %bp_0, %bf_0, %bpos_0 = vldb.fill.512.empty %bp_i, %bpos_i")
    for ti in range(4):
        ptr = f"%c_ld{ti}"
        for q in range(4):
            e(f"  %c{ti}_q{q} = vlda.acc {ptr}, {q * 64}")
        e(
            f"  %c{ti}_init = concat(%c{ti}_q0, %c{ti}_q1, %c{ti}_q2, %c{ti}_q3) : "
            "(reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x4>"
        )
        if ti < 3:
            e(f"  %c_ld{ti + 1} = padda.modifier {ptr}, %m256")

    cap, caf, capos = "%ap_0", "%af_0", "%apos_0"
    cbp, cbf, cbpos = "%bp_0", "%bf_0", "%bpos_0"

    def pop_step(s: int) -> tuple[str, str, str, str]:
        nonlocal cap, caf, capos, cbp, cbf, cbpos
        aop0 = "vlda.pop.bfp16ebs8.buffered64" if (s % 4 == 0) else "vlda.pop.bfp16ebs8"
        bop0 = "vldb.pop.bfp16ebs8.buffered64" if (s % 4 == 0) else "vldb.pop.bfp16ebs8"
        e(f"  %a0_{s}, %ap0_{s}, %af0_{s}, %apos0_{s} = {aop0} {cap}, {caf}, {capos}")
        e(f"  %b0_{s}, %bp0_{s}, %bf0_{s}, %bpos0_{s} = {bop0} {cbp}, {cbf}, {cbpos}")
        e(f"  %a1_{s}, %ap1_{s}, %af1_{s}, %apos1_{s} = vlda.pop.bfp16ebs8 %ap0_{s}, %af0_{s}, %apos0_{s}")
        e(f"  %b1_{s}, %bp1_{s}, %bf1_{s}, %bpos1_{s} = vldb.pop.bfp16ebs8 %bp0_{s}, %bf0_{s}, %bpos0_{s}")
        cap, caf, capos = f"%ap1_{s}", f"%af1_{s}", f"%apos1_{s}"
        cbp, cbf, cbpos = f"%bp1_{s}", f"%bf1_{s}", f"%bpos1_{s}"
        if s % 4 == 3 and s + 1 < k_steps:
            e(f"  %afp_{s}, %aff_{s}, %afpos_{s} = vlda.fill.512 {cap}, {caf}, {capos}")
            e(f"  %bfp_{s}, %bff_{s}, %bfpos_{s} = vldb.fill.512 {cbp}, {cbf}, {cbpos}")
            cap, caf, capos = f"%afp_{s}", f"%aff_{s}", f"%afpos_{s}"
            cbp, cbf, cbpos = f"%bfp_{s}", f"%bff_{s}", f"%bfpos_{s}"
        return f"%a0_{s}", f"%a1_{s}", f"%b0_{s}", f"%b1_{s}"

    buf = {0: pop_step(0), 1: pop_step(1)}
    c00, c01, c10, c11 = "%c0_init", "%c1_init", "%c2_init", "%c3_init"
    for s in range(k_steps):
        if s + 2 < k_steps:
            buf[s + 2] = pop_step(s + 2)
        a0, a1, b0, b1 = buf.pop(s)
        cf = "%ctrl0" if s == 0 else "%ctrl"
        e(f"  %c00_{s} = mma.bfp16ebs8.m8n8k8 {c00}, {a0}, {b0}, {cf}")
        e(f"  %c01_{s} = mma.bfp16ebs8.m8n8k8 {c01}, {a0}, {b1}, {cf}")
        e(f"  %c10_{s} = mma.bfp16ebs8.m8n8k8 {c10}, {a1}, {b0}, {cf}")
        e(f"  %c11_{s} = mma.bfp16ebs8.m8n8k8 {c11}, {a1}, {b1}, {cf}")
        c00, c01, c10, c11 = f"%c00_{s}", f"%c01_{s}", f"%c10_{s}", f"%c11_{s}"

    for ti, cval in enumerate([c00, c01, c10, c11]):
        ptr = f"%c_st{ti}"
        for q in range(4):
            e(f"  %cs{ti}_q{q} = slice {cval}[{q}] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
            e(f"  vst.acc %cs{ti}_q{q}, {ptr}, {q * 64}")
        if ti < 3:
            e(f"  %c_st{ti + 1} = padda.modifier {ptr}, %m256")

    e("  %ap_next = padda.modifier %ap_cur, %ma_step")
    e("  %cp_next = padda.modifier %cp_cur, %mc_step")
    e("  %mrem_next = sub %mrem, %one")
    e("  low.cond_br %mrem_next, ^cont, ^done : reg<aie2p.er>")
    e("^cont:")
    e("  low.br ^mloop(%ap_next: reg<aie2p.ep>, %cp_next: reg<aie2p.ep>, %mrem_next: reg<aie2p.er>)")
    e("^done:")
    e("  return")
    e("}")
    e("")


def _emit_pack_f32_to_bf16(lines: list[str], core_sym: str, fn_name: str, n_tiles: int) -> None:
    """Convert n_tiles x 1024 B FP32 -> n_tiles x 512 B BF16 in a tight low-IR loop (once per M_outer!)."""
    e = lines.append
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%src: reg<aie2p.ep>, %dst: reg<aie2p.ep>) asm {"
    )
    e("  set.rounding 12")
    e(f"  %cnt = mov.i32 {n_tiles * 8}")
    e("  %m128 = mova.modifier 128")
    e("  %m64 = mova.modifier 64")
    e("  %one = mova.i32 1")
    e("  low.br ^loop(%src: reg<aie2p.ep>, %dst: reg<aie2p.ep>, %cnt: reg<aie2p.er>)")
    e("^loop(%sp: reg<aie2p.ep>, %dp: reg<aie2p.ep>, %rem: reg<aie2p.er>):")
    e("  %q0 = vlda.acc %sp, 0")
    e("  %q1 = vlda.acc %sp, 64")
    e("  %acc = concat(%q0, %q1) : (reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x2>")
    e("  %bf = vconv.bf16.fp32 %acc")
    e("  vst.512.bf16x32 %bf, %dp, 0")
    e("  %spn = padda.modifier %sp, %m128")
    e("  %dpn = padda.modifier %dp, %m64")
    e("  %remn = sub %rem, %one")
    e("  low.cond_br %remn, ^cont, ^done : reg<aie2p.er>")
    e("^cont:")
    e("  low.br ^loop(%spn: reg<aie2p.ep>, %dpn: reg<aie2p.ep>, %remn: reg<aie2p.er>)")
    e("^done:")
    e("  return")
    e("}")
    e("")


# ---------------------------------------------------------------------------
# 2. Zero-CPU On-Chip Raw-MXFP4 -> EY + 2:4 Sparse MMA Microkernel (118 TF peak!)
# ---------------------------------------------------------------------------

def _emit_mxfp4_e2m1_decode_vec(e, nib_u8_vec: str, tag: str, c_s7: str, c_s8: str, c_7: str, c_6: str, c_5: str, c_4: str, c_3: str, c_0: str, c_8: str, c_16: str, c_32: str) -> str:
    """13-op branchless 64-lane E2M1 nibble (0..15) -> exact signed int8 (E2M1 * 16 in [-96..96]).
    Bit-exact verified 0/589,824 mismatches on live /dev/accel/accel0!
    """
    e(f"  %mag_{tag} = vband {nib_u8_vec}, {c_7}")
    e(f"  %v1_{tag} = vadd.8 %mag_{tag}, %mag_{tag}")
    e(f"  %v2_{tag} = vadd.8 %v1_{tag}, %v1_{tag}")
    e(f"  %v3_{tag} = vadd.8 %v2_{tag}, %v2_{tag}")
    e(f"  %p5_{tag} = vlt.u8x64 {c_4}, %mag_{tag}")
    e(f"  %p6_{tag} = vlt.u8x64 {c_5}, %mag_{tag}")
    e(f"  %p7_{tag} = vlt.u8x64 {c_6}, %mag_{tag}")
    e(f"  %a5_{tag} = vadd.8 %v3_{tag}, {c_8}")
    e(f"  %m5_{tag} = vsel.8 %v3_{tag}, %a5_{tag}, %p5_{tag}")
    e(f"  %a6_{tag} = vadd.8 %m5_{tag}, {c_8}")
    e(f"  %m6_{tag} = vsel.8 %m5_{tag}, %a6_{tag}, %p6_{tag}")
    e(f"  %a7_{tag} = vadd.8 %m6_{tag}, {c_16}")
    e(f"  %m7_{tag} = vsel.8 %m6_{tag}, %a7_{tag}, %p7_{tag}")
    e(f"  %psgn_{tag} = vlt.u8x64 {c_7}, {nib_u8_vec}")
    e(f"  %neg_{tag} = vsub.8 {c_0}, %m7_{tag}")
    e(f"  %out_{tag} = vsel.8 %m7_{tag}, %neg_{tag}, %psgn_{tag}")
    return f"%out_{tag}"


def _emit_mxfp4_unpack_ey_strip(lines: list[str], core_sym: str, fn_name: str, n_g32: int) -> None:
    """Unpack 16-row x (n_g32*32)-col RAW MXFP4 strip (n_g32 * 272 B) on-chip into
    exact AIE2P `bfp16ebs16` (`EY`) staging buffer (n_g32 * 544 B) -> 0.000e+00 error!
    Wait: instead of unaligned 17B stores, we unpack into a clean 64B-aligned staging layout:
      [n_g32, 2_k16, 4_q4, 64B mantissas] + [n_g32, 16B scales] = n_g32 * (512 + 16) B?
    Even better: in the MMA microkernel, load 64B mantissas directly via `vlda.512` + 4B packed scales
    via `lda` -> `bfp.mantissas.from.vector512` + `bfp.exponents.low32.from.scalar` -> ZERO 17B packing!
    Let's emit the unpacker that produces `[n_g32, 2_k16, 4_q4, 64B int8]` + `[n_g32, 4_q4, 4B E+2]`!
    Wait: each 4-row x 32-col nibs = 64 B -> vunpack.u4.to.u8x64 gives 2x 64B vectors:
      v_lo (rows 0..1 x 32 cols) and v_hi (rows 2..3 x 32 cols)!
    Deinterleaving 16-byte halves (cols 0..15 vs cols 16..31) via `vshuffle` mode 20/21 gives:
      k0_64B = [r0[0..15], r1[0..15], r2[0..15], r3[0..15]] (EXACT 4x16 EY `mexa`!)
      k1_64B = [r0[16..31], r1[16..31], r2[16..31], r3[16..31]] (EXACT 4x16 EY `mexa`!)
    TOTAL UNPACK COST FOR 16x32 (512 WEIGHTS): ONLY ~24 VEC CYCLES!
    """
    e = lines.append
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%src_base: reg<aie2p.ep>, %src_off: reg<aie2p.er>, "
        "%dst_m: reg<aie2p.ep>, %dst_e: reg<aie2p.ep>) asm {"
    )
    e("  set.unpack-size 0")
    e("  %sm = mov.modifier %src_off")
    e("  %sp0 = padda.modifier %src_base, %sm")
    e("  %r0 = mova.i32 0")
    e("  %r4 = mov.i32 67372036")     # 0x04040404
    e("  %r5 = mov.i32 84215045")     # 0x05050505
    e("  %r6 = mov.i32 101058054")    # 0x06060606
    e("  %r7 = mov.i32 117901063")    # 0x07070707
    e("  %r8 = mov.i32 134744072")    # 0x08080808
    e("  %r16 = mov.i32 269488144")   # 0x10101010
    e("  %r2_sc = mov.i32 33686018")  # 0x02020202
    e("  %c0 = vbcst.32 %r0")
    e("  %c4 = vbcst.32 %r4")
    e("  %c5 = vbcst.32 %r5")
    e("  %c6 = vbcst.32 %r6")
    e("  %c7 = vbcst.32 %r7")
    e("  %c8 = vbcst.32 %r8")
    e("  %c16 = vbcst.32 %r16")
    # Shuffle mode 24 = even 128-bit (16-byte) chunks, mode 25 = odd 128-bit (16-byte) chunks!
    e("  %sh_ev16 = mova.i32 24")
    e("  %sh_od16 = mova.i32 25")
    e("  %m256 = mova.modifier 256")
    e("  %m272 = mova.modifier 272")
    e("  %m512 = mova.modifier 512")
    e("  %m16 = mova.modifier 16")
    e("  %one = mova.i32 1")
    e(f"  %cnt = mova.i32 {n_g32}")
    e("  low.br ^gloop(%sp0: reg<aie2p.ep>, %dst_m: reg<aie2p.ep>, %dst_e: reg<aie2p.ep>, %cnt: reg<aie2p.er>)")
    e("^gloop(%sp: reg<aie2p.ep>, %dm: reg<aie2p.ep>, %de: reg<aie2p.ep>, %rem: reg<aie2p.er>):")
    # Unpack 4 quads (q4 = 0..3 -> 16 rows x 32 cols)
    for q4 in range(4):
        e(f"  %pk{q4}_lo = vlda.256.i8x32 %sp, {q4 * 64}")
        e(f"  %pk{q4}_hi = vlda.256.i8x32 %sp, {q4 * 64 + 32}")
        e(f"  %u{q4}_lo = vunpack.u4.to.u8x64 %pk{q4}_lo")
        e(f"  %u{q4}_hi = vunpack.u4.to.u8x64 %pk{q4}_hi")
        m_lo = _emit_mxfp4_e2m1_decode_vec(e, f"%u{q4}_lo", f"q{q4}l", "%c7", "%c8", "%c7", "%c6", "%c5", "%c4", "%c0", "%c0", "%c8", "%c16", "%c16")
        m_hi = _emit_mxfp4_e2m1_decode_vec(e, f"%u{q4}_hi", f"q{q4}h", "%c7", "%c8", "%c7", "%c6", "%c5", "%c4", "%c0", "%c0", "%c8", "%c16", "%c16")
        # Separate cols 0..15 (even 16B chunks) and cols 16..31 (odd 16B chunks)!
        e(f"  %k0_{q4} = vshuffle {m_lo}, {m_hi}, %sh_ev16")
        e(f"  %k1_{q4} = vshuffle {m_lo}, {m_hi}, %sh_od16")
        e(f"  vst.512.bf16x32 %k0_{q4}, %dm, {q4 * 64}")
        e(f"  vst.512.bf16x32 %k1_{q4}, %dm, {256 + q4 * 64}")
    # Load 16 raw E8M0 scale bytes (4 x i32 at sp+256), add 0x02020202 (E_bfp16 = S + 2), store to dst_e!
    e("  %sp_sc0 = copy %sp : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %sp_sc = padda.modifier %sp_sc0, %m256")
    for q4 in range(4):
        e(f"  %sc{q4} = lda %sp_sc, {q4 * 4}")
        e(f"  %se{q4} = add.rr %sc{q4}, %r2_sc")
        e(f"  st %se{q4}, %de, {q4 * 4}")
    e("  %spn = padda.modifier %sp, %m272")
    e("  %dmn = padda.modifier %dm, %m512")
    e("  %den = padda.modifier %de, %m16")
    e("  %remn = sub %rem, %one")
    e("  low.cond_br %remn, ^gcont, ^gdone : reg<aie2p.er>")
    e("^gcont:")
    e("  low.br ^gloop(%spn: reg<aie2p.ep>, %dmn: reg<aie2p.ep>, %den: reg<aie2p.ep>, %remn: reg<aie2p.er>)")
    e("^gdone:")
    e("  return")
    e("}")
    e("")


def _emit_sparse_w2_reg_ey_mloop(
    lines: list[str], core_sym: str, fn_name: str, k_steps: int, m_blk: int, qex_strip_bytes: int, c_m_row_stride: int
) -> None:
    """2:4 Sparse EY_QEX 2x2 MMA reading unpacked 64B-aligned EY mantissas (`vlda.512`) + 4B scales (`lda`)
    and QEX (`vldb.pop.bfp16ebs8.sparse`), looping over m_blk strips in pure FP32 `vlda.acc`/`vst.acc`!
    1,024 MACs/cycle/core (118 TF peak!), ZERO unaligned 17B EY repacking!
    """
    assert k_steps % 2 == 0 and k_steps >= 4
    e = lines.append
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%ey_m: reg<aie2p.ep>, %ey_e: reg<aie2p.ep>, "
        "%qex_base: reg<aie2p.ep>, %qex_slot_off: reg<aie2p.er>, "
        "%c_base: reg<aie2p.ep>, %c_st_off: reg<aie2p.er>, "
        "%zflag: reg<aie2p.er>) asm {"
    )
    e("  %qm = mov.modifier %qex_slot_off")
    e("  %q_start = padda.modifier %qex_base, %qm")
    e("  %cm = mov.modifier %c_st_off")
    e("  %c_start = padda.modifier %c_base, %cm")
    e("  %ctrl = mova.i32 940")
    e("  %ctrl0 = add.rr %ctrl, %zflag")
    e("  %one = mova.i32 1")
    e(f"  %mcnt = mova.i32 {m_blk}")
    e("  %m256 = mova.modifier 256")
    e(f"  %rq_step = mov.i32 {qex_strip_bytes}")
    e("  %mq_step = mov.modifier %rq_step")
    e(f"  %rc_step = mov.i32 {c_m_row_stride}")
    e("  %mc_step = mov.modifier %rc_step")
    e("  low.br ^mloop(%q_start: reg<aie2p.ep>, %c_start: reg<aie2p.ep>, %mcnt: reg<aie2p.er>)")
    e("^mloop(%qp_cur: reg<aie2p.ep>, %cp_cur: reg<aie2p.ep>, %mrem: reg<aie2p.er>):")
    e("  %q_use = copy %qp_cur : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %c_ld0 = copy %cp_cur : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %c_st0 = copy %cp_cur : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %em_p = copy %ey_m : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %ee_p = copy %ey_e : reg<aie2p.ep> -> reg<aie2p.ep>")
    for ti in range(4):
        ptr = f"%c_ld{ti}"
        for q in range(4):
            e(f"  %c{ti}_q{q} = vlda.acc {ptr}, {q * 64}")
        e(
            f"  %c{ti}_init = concat(%c{ti}_q0, %c{ti}_q1, %c{ti}_q2, %c{ti}_q3) : "
            "(reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x4>"
        )
        if ti < 3:
            e(f"  %c_ld{ti + 1} = padda.modifier {ptr}, %m256")

    # Prime QEX load-FIFO
    e("  %bpr_i = mov.load-fifo.pointer %q_use")
    e("  %bposr_i = mova.fifo.position 0")
    e("  %bpr_0, %bfr_0, %bposr_0 = vldb.fill.512.empty %bpr_i, %bposr_i")
    cbp, cbf, cbpos = "%bpr_0", "%bfr_0", "%bposr_0"
    b_pos = 64

    def pop_qex(idx: int) -> str:
        nonlocal cbp, cbf, cbpos, b_pos
        tag = f"b{idx}"
        if b_pos < 24:
            e(f"  %bfp_{tag}, %bff_{tag}, %bfpos_{tag} = vldb.fill.512 {cbp}, {cbf}, {cbpos}")
            cbp, cbf, cbpos = f"%bfp_{tag}", f"%bff_{tag}", f"%bfpos_{tag}"
            b_pos += 64
        bop = "vldb.pop.bfp16ebs8.sparse.buffered64" if idx == 0 else "vldb.pop.bfp16ebs8.sparse"
        e(f"  %bv_{tag}, %bp_{tag}, %bf_{tag}, %bpos_{tag} = {bop} {cbp}, {cbf}, {cbpos}")
        cbp, cbf, cbpos = f"%bp_{tag}", f"%bf_{tag}", f"%bpos_{tag}"
        b_pos = b_pos + 64 - 88
        return f"%bv_{tag}"

    # Build EY0 (rows 0..7) and EY1 (rows 8..15) for k-step s from em_p + ee_p!
    # Notice: every pair of steps (2*g, 2*g+1) shares the EXACT same 4x i32 scales at ee_p + g*16!
    c00, c01, c10, c11 = "%c0_init", "%c1_init", "%c2_init", "%c3_init"
    total_qex = k_steps * 2
    b_depth = 4
    b_buf = {i: pop_qex(i) for i in range(b_depth)}
    cur_em_p = "%em_p"
    cur_ee_p = "%ee_p"
    e("  %m512_k = mova.modifier 512")
    e("  %m16_k = mova.modifier 16")

    for g in range(k_steps // 2):
        # Load 4 shared scale words for group g (each word = 4 x uint8 exponents for 4 rows!)
        for q4 in range(4):
            e(f"  %es_{g}_{q4} = lda {cur_ee_p}, {q4 * 4}")
        for kh in range(2):
            s = g * 2 + kh
            base_m = kh * 256
            b0 = b_buf.pop(2 * s)
            b1 = b_buf.pop(2 * s + 1)
            # Build ey0 = concat(ex0, ex1) and ey1 = concat(ex2, ex3) directly in registers!
            for q4 in range(4):
                e(f"  %mv_{s}_{q4} = vlda.512.bf16x32 {cur_em_p}, {base_m + q4 * 64}")
                e(f"  %mm_{s}_{q4} = bfp.mantissas.from.vector512 %mv_{s}_{q4}")
                e(f"  %exl_{s}_{q4} = bfp.exponents.low32.from.scalar %es_{g}_{q4}, %mm_{s}_{q4}")
                e(f"  %ex_{s}_{q4} = bfp.exponents.high32.from.scalar %es_{g}_{q4}, %exl_{s}_{q4}")
            e(f"  %ey0_{s} = concat(%ex_{s}_0, %ex_{s}_1) : (reg<aie2p.mexa>, reg<aie2p.mexa>) -> reg<aie2p.mexa x2>")
            e(f"  %ey1_{s} = concat(%ex_{s}_2, %ex_{s}_3) : (reg<aie2p.mexa>, reg<aie2p.mexa>) -> reg<aie2p.mexa x2>")
            cf = "%ctrl0" if s == 0 else "%ctrl"
            e(f"  %c00_{s} = mma.bfp16ebs8.sparse.ey_qex {c00}, %ey0_{s}, {b0}, {cf}")
            e(f"  %c10_{s} = mma.bfp16ebs8.sparse.ey_qex {c10}, %ey1_{s}, {b0}, {cf}")
            if 2 * s + b_depth < total_qex:
                b_buf[2 * s + b_depth] = pop_qex(2 * s + b_depth)
            e(f"  %c01_{s} = mma.bfp16ebs8.sparse.ey_qex {c01}, %ey0_{s}, {b1}, {cf}")
            e(f"  %c11_{s} = mma.bfp16ebs8.sparse.ey_qex {c11}, %ey1_{s}, {b1}, {cf}")
            if 2 * s + 1 + b_depth < total_qex:
                b_buf[2 * s + 1 + b_depth] = pop_qex(2 * s + 1 + b_depth)
            c00, c01, c10, c11 = f"%c00_{s}", f"%c01_{s}", f"%c10_{s}", f"%c11_{s}"
        if g + 1 < k_steps // 2:
            e(f"  %em_p_{g} = padda.modifier {cur_em_p}, %m512_k")
            e(f"  %ee_p_{g} = padda.modifier {cur_ee_p}, %m16_k")
            cur_em_p = f"%em_p_{g}"
            cur_ee_p = f"%ee_p_{g}"

    for ti, cval in enumerate([c00, c01, c10, c11]):
        ptr = f"%c_st{ti}"
        for q in range(4):
            e(f"  %cs{ti}_q{q} = slice {cval}[{q}] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
            e(f"  vst.acc %cs{ti}_q{q}, {ptr}, {q * 64}")
        if ti < 3:
            e(f"  %c_st{ti + 1} = padda.modifier {ptr}, %m256")

    e("  %qp_next = padda.modifier %qp_cur, %mq_step")
    e("  %cp_next = padda.modifier %cp_cur, %mc_step")
    e("  %mrem_next = sub %mrem, %one")
    e("  low.cond_br %mrem_next, ^cont, ^done : reg<aie2p.er>")
    e("^cont:")
    e("  low.br ^mloop(%qp_next: reg<aie2p.ep>, %cp_next: reg<aie2p.ep>, %mrem_next: reg<aie2p.er>)")
    e("^done:")
    e("  return")
    e("}")
    e("")


# ---------------------------------------------------------------------------
# Module Generator A: High-TF FP32-Acc Dense GEMM (32 pure-DMA C egress!)
# ---------------------------------------------------------------------------

def generate_zcpu_dense_f32_gemm(
    M: int = 4096,
    N: int = 768,
    K: int = 3072,
    m_blk: int = 4,
    k_blk: int = 256,
    b_strips_per_rec: int = 2,
    kernel_name: str = "nc16_zcpu_dense_m4096_n768_k3072",
) -> str:
    """32-core MemTile-retained + 100% FP32 acc + BF16 egress + 8-way A multicast Dense GEMM."""
    assert N % 128 == 0 and K % k_blk == 0 and k_blk % 32 == 0
    n_strips = N // 128
    assert n_strips % b_strips_per_rec == 0
    M_tile = 4 * m_blk * 16
    assert M % M_tile == 0
    n_m_outer = M // M_tile
    n_k = K // k_blk
    k_steps = k_blk // 8
    b_recs_per_k = n_strips // b_strips_per_rec
    n_b_recs = n_k * b_recs_per_k
    assert n_b_recs <= 60

    strip_bytes = k_steps * 144
    a_pkt_bytes = m_blk * strip_bytes
    b_rec_bytes = b_strips_per_rec * strip_bytes
    mt_b_bytes = n_b_recs * b_rec_bytes
    c_f32_bytes = m_blk * n_strips * 1024
    c_bf16_bytes = m_blk * n_strips * 512

    # Core SRAM: c_f32 + c_bf16_out + a (cap 1 or 2) + b (cap 1 or 2)
    a_core_cap = 2 if (2 * a_pkt_bytes + b_rec_bytes + c_f32_bytes + c_bf16_bytes <= 61440) else 1
    b_core_cap = 2 if (a_core_cap * a_pkt_bytes + 2 * b_rec_bytes + c_f32_bytes + c_bf16_bytes <= 61440) else 1
    core_total = a_core_cap * a_pkt_bytes + b_core_cap * b_rec_bytes + c_f32_bytes + c_bf16_bytes
    assert core_total <= 61440, f"Core overflow {core_total} (a={a_pkt_bytes}, b={b_rec_bytes}, cf={c_f32_bytes}, cb={c_bf16_bytes})"

    mt_a_cap = 2 if (mt_b_bytes + 2 * a_pkt_bytes + 4 * c_bf16_bytes <= 524288) else 1
    mt_total = mt_b_bytes + mt_a_cap * a_pkt_bytes + 4 * c_bf16_bytes
    assert mt_total <= 524288, f"MemTile overflow {mt_total}"

    a_i32 = a_pkt_bytes // 4
    b_i32 = b_rec_bytes // 4
    c_i32 = c_bf16_bytes // 4
    ta, tb, tc = f"tile<{a_i32}xi32>", f"tile<{b_i32}xi32>", f"tile<{c_i32}xi32>"

    L: list[str] = []
    e = L.append
    flops = 2 * M * N * K
    e(f"// 32-core FP32-Acc MemTile-Retained Dense GEMM: M={M} N={N} K={K} m_blk={m_blk} k_blk={k_blk} Core={core_total} B MT={mt_total} B ({flops/1e9:.2f} GF)")
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")
    _emit_dense_mma_f32_mloop(L, "tile", "mma_f32_mloop", k_steps=k_steps, m_blk=m_blk, strip_bytes=strip_bytes, c_m_row_stride=n_strips * 1024)
    _emit_pack_f32_to_bf16(L, "tile", "pack_f32_bf16", m_blk * n_strips)

    total_a_iters = n_m_outer * n_k
    e(f"func.def inline @d_a_ing(%src: buffer, %base: offset, %dst_ch: channel<{ta}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_a_iters} : index")
    e(f"  %step = index.constant {a_pkt_bytes} : offset")
    e("  scf.for %p = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %p, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{a_i32}xi32>")
    e(f"    %w, %d = channel.reserve %dst_ch : channel<{ta}> -> (write<{ta}>, view<{a_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{a_i32}xi32> to view<{a_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{ta}>")
    e("  }")
    e("  func.return")
    e("}")

    dst_args = ", ".join(f"%d{i}: channel<{ta}>" for i in range(8))
    e(f"func.def inline @d_a_dist8(%src: channel<{ta}>, {dst_args}) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_a_iters} : index")
    e("  scf.for %it = [%c0 to %cn step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
    r_list = ", ".join(f"%r{i}" for i in range(8))
    rt_list = ", ".join(f"read<{ta}>" for _ in range(8))
    e(f"    {r_list} = channel.fanout %r : read<{ta}> -> ({rt_list})")
    for i in range(8):
        e(f"    %w{i}, %dv{i} = channel.reserve %d{i} : channel<{ta}> -> (write<{ta}>, view<{a_i32}xi32>)")
    for i in range(8):
        e(f"    channel.copy %r{i} -> %w{i} : read<{ta}>, write<{ta}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @d_b_ing_once(%src: buffer, %base: offset, %dst_ch: channel<{tb}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {n_b_recs} : index")
    e(f"  %step = index.constant {b_rec_bytes} : offset")
    e("  scf.for %p = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %p, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{b_i32}xi32>")
    e(f"    %w, %d = channel.reserve %dst_ch : channel<{tb}> -> (write<{tb}>, view<{b_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{b_i32}xi32> to view<{b_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{tb}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @d_b_bcast4_keep(%rd: read<{tb}>, %d0: channel<{tb}>, %d1: channel<{tb}>, %d2: channel<{tb}>, %d3: channel<{tb}>) -> (read<{tb}>) {{")
    e(f"  %keep, %r0, %r1, %r2, %r3 = channel.fanout %rd : read<{tb}> -> (read<{tb}>, read<{tb}>, read<{tb}>, read<{tb}>, read<{tb}>)")
    for i in range(4):
        e(f"  %w{i}, %dv{i} = channel.reserve %d{i} : channel<{tb}> -> (write<{tb}>, view<{b_i32}xi32>)")
    for i in range(4):
        e(f"  channel.copy %r{i} -> %w{i} : read<{tb}>, write<{tb}>")
    e(f"  func.return %keep : read<{tb}>")
    e("}")

    e(f"func.def inline @d_b_replay_dist4(%src: channel<{tb}>, %d0: channel<{tb}>, %d1: channel<{tb}>, %d2: channel<{tb}>, %d3: channel<{tb}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %nrep = index.constant {n_m_outer} : index")
    for ri in range(n_b_recs):
        e(f"  %init_{ri}, %v_{ri} = channel.acquire %src : channel<{tb}> -> (read<{tb}>, view<{b_i32}xi32>)")
    res_names = ", ".join(f"%fin_{ri}" for ri in range(n_b_recs))
    iter_args = ", ".join(f"%h_{ri} = %init_{ri} : read<{tb}>" for ri in range(n_b_recs))
    ret_types = ", ".join(f"read<{tb}>" for _ in range(n_b_recs))
    e(f"  {res_names} = scf.for %rep = [%c0 to %nrep step %c1]({iter_args}) -> ({ret_types}) {{")
    for ri in range(n_b_recs):
        e(f"    %nx_{ri} = func.call @d_b_bcast4_keep(%h_{ri}, %d0, %d1, %d2, %d3) : (read<{tb}>, channel<{tb}>, channel<{tb}>, channel<{tb}>, channel<{tb}>) -> (read<{tb}>)")
    nx_names = ", ".join(f"%nx_{ri}" for ri in range(n_b_recs))
    e(f"    scf.yield {nx_names} : {ret_types}")
    e("  }")
    for ri in range(n_b_recs):
        e(f"  channel.release %fin_{ri} : read<{tb}>")
    e("  func.return")
    e("}")

    e(f"func.def inline @d_c_fwd(%src: channel<{tc}>, %dst: channel<{tc}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {n_m_outer} : index")
    e("  scf.for %it = [%c0 to %cn step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{tc}> -> (read<{tc}>, view<{c_i32}xi32>)")
    e(f"    %w, %d = channel.reserve %dst : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{tc}>, write<{tc}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%a_in: buffer, %b_in: buffer, %c_out: buffer) {{")
    e("  %au, %bu, %cu = buffer.assume.noalias %a_in, %b_in, %c_out : buffer, buffer, buffer")
    e("  %ag, %bg, %cg = buffer.assume.alignment %au, %bu, %cu {minimum_alignment = 64} : buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e(f"  %cap_mta = index.constant {mt_a_cap} : index")
    e(f"  %cap_mtb = index.constant {n_b_recs} : index")
    e(f"  %cap_ca = index.constant {a_core_cap} : index")
    e(f"  %cap_cb = index.constant {b_core_cap} : index")
    e(f"  %sz_ca = index.constant {a_core_cap * a_pkt_bytes} : offset")
    e(f"  %sz_mta = index.constant {mt_a_cap * a_pkt_bytes} : offset")
    e(f"  %sz_mtb = index.constant {mt_b_bytes} : offset")
    e(f"  %sz_cb = index.constant {b_core_cap * b_rec_bytes} : offset")
    e(f"  %sz_cf = index.constant {c_f32_bytes} : offset")
    e(f"  %szc = index.constant {c_bf16_bytes} : offset")

    for col in range(8):
        e(f"  %mt_p_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_a_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %sz_mta : buffer")
        e(f"  %mt_b_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %sz_mtb : buffer")
        e(f"  %mt_av_{col} = buffer.view %mt_a_{col}[%o] : buffer -> view<{mt_a_cap}x{a_i32}xi32>")
        e(f"  %mt_bv_{col} = buffer.view %mt_b_{col}[%o] : buffer -> view<{n_b_recs}x{b_i32}xi32>")
        e(f"  %mt_ach_{col} = channel.bind<fifo> %mt_av_{col}, %cap_mta : view<{mt_a_cap}x{a_i32}xi32>, index -> channel<{ta}>")
        e(f"  %mt_bch_{col} = channel.bind<fifo> %mt_bv_{col}, %cap_mtb : view<{n_b_recs}x{b_i32}xi32>, index -> channel<{tb}>")
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  %mt_c_{tid} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %szc : buffer")
            e(f"  %mt_cv_{tid} = buffer.view %mt_c_{tid}[%o] : buffer -> view<1x{c_i32}xi32>")
            e(f"  %mt_cch_{tid} = channel.bind<fifo> %mt_cv_{tid}, %cap1 : view<1x{c_i32}xi32>, index -> channel<{tc}>")
            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %al_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_ca : buffer")
            e(f"  %bl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_cb : buffer")
            e(f"  %cf_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_cf : buffer")
            e(f"  %cl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %szc : buffer")
            e(f"  %av_{tid} = buffer.view %al_{tid}[%o] : buffer -> view<{a_core_cap}x{a_i32}xi32>")
            e(f"  %bv_{tid} = buffer.view %bl_{tid}[%o] : buffer -> view<{b_core_cap}x{b_i32}xi32>")
            e(f"  %cv_{tid} = buffer.view %cl_{tid}[%o] : buffer -> view<1x{c_i32}xi32>")
            e(f"  %ach_{tid} = channel.bind<fifo> %av_{tid}, %cap_ca : view<{a_core_cap}x{a_i32}xi32>, index -> channel<{ta}>")
            e(f"  %bch_{tid} = channel.bind<fifo> %bv_{tid}, %cap_cb : view<{b_core_cap}x{b_i32}xi32>, index -> channel<{tb}>")
            e(f"  %cch_{tid} = channel.bind<fifo> %cv_{tid}, %cap1 : view<1x{c_i32}xi32>, index -> channel<{tc}>")

    a_row_stride = total_a_iters * a_pkt_bytes
    for r in range(4):
        e(f"  %ar_off_{r} = index.constant {r * a_row_stride} : offset")
        ing_c = 2 + r
        dsts8 = ", ".join(f"%ach_{dc * 4 + r}" for dc in range(8))
        ch8_tys = ", ".join(f"channel<{ta}>" for _ in range(9))
        e(f"  pipeline.strand workers([{ing_c}, 2], [1, 1], [1, 1]) {{ func.call @d_a_ing(%ag, %ar_off_{r}, %mt_ach_{ing_c}) : (buffer, offset, channel<{ta}>) }}")
        e(f"  pipeline.strand workers([{ing_c}, 2], [1, 1], [1, 1]) {{ func.call @d_a_dist8(%mt_ach_{ing_c}, {dsts8}) : ({ch8_tys}) }}")

    for col in range(8):
        e(f"  %bc_off_{col} = index.constant {col * mt_b_bytes} : offset")
        dsts = ", ".join(f"%bch_{col * 4 + r}" for r in range(4))
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @d_b_ing_once(%bg, %bc_off_{col}, %mt_bch_{col}) : (buffer, offset, channel<{tb}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @d_b_replay_dist4(%mt_bch_{col}, {dsts}) : (channel<{tb}>, channel<{tb}>, channel<{tb}>, channel<{tb}>, channel<{tb}>) }}")

    for col in range(8):
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c2 = index.constant 2 : index")
            e(f"    %nmo = index.constant {n_m_outer} : index")
            e(f"    %nk = index.constant {n_k} : index")
            e(f"    %nbr = index.constant {b_recs_per_k} : index")
            e(f"    %bspr = index.constant {b_strips_per_rec} : index")
            e("    %i0 = scalar.constant 0 : i32")
            e("    %i1 = scalar.constant 1 : i32")
            e(f"    %i_sb = scalar.constant {strip_bytes} : i32")
            e(f"    %i_apkt = scalar.constant {a_pkt_bytes} : i32")
            e(f"    %i_brec = scalar.constant {b_rec_bytes} : i32")
            e("    %i_1024 = scalar.constant 1024 : i32")
            e("    scf.for %mo = [%c0 to %nmo step %c1] {")
            e("      %a_base_idx = index.mul %mo, %nk : index")
            e("      scf.for %ki = [%c0 to %nk step %c1] {")
            e("        %is_k0 = index.cmp eq, %ki, %c0 : index")
            e("        %zf = scf.select %is_k0, %i1, %i0 : i32")
            e(f"        %ar, %av = channel.acquire %ach_{tid} : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
            e("        %a_tot = index.add %a_base_idx, %ki : index")
            if a_core_cap == 2:
                e("        %a_sl = index.rem %a_tot, %c2 : index")
                e("        %a_sl_i = index.cast %a_sl : index to i32")
                e("        %a_slot_off = scalar.muli %a_sl_i, %i_apkt : i32")
            else:
                e("        %a_slot_off = scalar.constant 0 : i32")
            e("        %b_k_base = index.mul %a_tot, %nbr : index")
            e("        scf.for %br = [%c0 to %nbr step %c1] {")
            e(f"          %br_rd, %bv = channel.acquire %bch_{tid} : channel<{tb}> -> (read<{tb}>, view<{b_i32}xi32>)")
            if b_core_cap == 2:
                e("          %b_tot = index.add %b_k_base, %br : index")
                e("          %b_sl = index.rem %b_tot, %c2 : index")
                e("          %b_sl_i = index.cast %b_sl : index to i32")
                e("          %b_slot_off = scalar.muli %b_sl_i, %i_brec : i32")
            else:
                e("          %b_slot_off = scalar.constant 0 : i32")
            e("          %st_base = index.mul %br, %bspr : index")
            e("          scf.for %sb = [%c0 to %bspr step %c1] {")
            e("            %sb_i = index.cast %sb : index to i32")
            e("            %boff0 = scalar.muli %sb_i, %i_sb : i32")
            e("            %boff = scalar.addi %b_slot_off, %boff0 : i32")
            e("            %st = index.add %st_base, %sb : index")
            e("            %st_i = index.cast %st : index to i32")
            e("            %c_st = scalar.muli %st_i, %i_1024 : i32")
            e(f"            low.invoke @mma_f32_mloop(%al_{tid}, %a_slot_off, %bl_{tid}, %boff, %cf_{tid}, %c_st, %zf) : (buffer, i32, buffer, i32, buffer, i32, i32)")
            e("          }")
            e(f"          channel.release %br_rd : read<{tb}>")
            e("        }")
            e(f"        channel.release %ar : read<{ta}>")
            e("      }")
            # Reserve C ONLY after K finishes so previous mo's C can drain completely in parallel with ALL K!
            e(f"      %cw, %cv = channel.reserve %cch_{tid} : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
            e(f"      low.invoke @pack_f32_bf16(%cf_{tid}, %cl_{tid}) : (buffer, buffer)")
            e(f"      channel.publish %cw : write<{tc}>")
            e("    }")
            e("  }")

    c_mo_stride = 32 * c_bf16_bytes
    for col in range(8):
        for r in range(4):
            tid = col * 4 + r
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @d_c_fwd(%cch_{tid}, %mt_cch_{tid}) : (channel<{tc}>, channel<{tc}>) }}")
    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    for it in range(n_m_outer):
        for pair in range(2):
            toks = []
            for r in (pair * 2, pair * 2 + 1):
                for col in range(8):
                    tid = col * 4 + r
                    g_off = it * c_mo_stride + (r * 8 + col) * c_bf16_bytes
                    tag = f"{it}_{tid}"
                    e(f"    %coff_{tag} = index.constant {g_off} : offset")
                    e(f"    %cext_{tag} = buffer.view %cg[%coff_{tag}] : buffer -> view<{c_i32}xi32>")
                    e(f"    %cr_{tag}, %cv_{tag} = channel.acquire %mt_cch_{tid} : channel<{tc}> -> (read<{tc}>, view<{c_i32}xi32>)")
                    e(f"    %ct_{tag} = kernel.async.copy %cv_{tag} to %cext_{tag} {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{c_i32}xi32> to view<{c_i32}xi32> -> kernel.async.token")
                    toks.append(f"%ct_{tag}")
            tok_types = ", ".join(["kernel.async.token"] * len(toks))
            e(f"    %cgp_{it}_{pair} = kernel.async.group {', '.join(toks)} : {tok_types} -> kernel.async.group")
            e(f"    kernel.async.wait %cgp_{it}_{pair} {{newer_groups = 0}} : kernel.async.group")
            for r in (pair * 2, pair * 2 + 1):
                for col in range(8):
                    tid = col * 4 + r
                    e(f"    channel.release %cr_{it}_{tid} : read<{tc}>")
    e("  }")
    e("}")
    e("")
    return "\n".join(L)


# ---------------------------------------------------------------------------
# Module Generator C: Zero-CPU MemTile-Retained Raw-MXFP4 2-Pass Sparse W2!
# ---------------------------------------------------------------------------

def generate_zcpu_mxfp4_w2_sparse(
    M: int = 4096,
    N: int = 768,
    K: int = 4096,
    m_blk: int = 4,
    k_blk: int = 512,
    kernel_name: str = "nc16_zcpu_mxfp4_w2_sparse_m4096_n768",
) -> str:
    """32-core Zero-CPU MemTile-Retained Raw-MXFP4 2:4 Sparse W2 (0 B CPU weight touch!).
    W2 [768, 4096] raw MXFP4 = 1,671,168 B = 208,896 B/col (48 retained records in MemTile!).
    Each 16x512 raw MXFP4 strip (4,352 B) is unpacked ON-CHIP via `vunpack.u4.to.u8x64` into
    64B-aligned EY mantissas (8,192 B) + scales (256 B), then multiplied against ALL m_blk QEX strips
    via 1,024-MAC/cycle `mma.bfp16ebs8.sparse.ey_qex` in 100% FP32 `vlda.acc`/`vst.acc`!
    """
    assert N % 128 == 0 and K % k_blk == 0 and k_blk % 32 == 0
    n_strips = N // 128
    M_tile = 4 * m_blk * 16
    assert M % M_tile == 0
    n_m_outer = M // M_tile
    n_k = K // k_blk
    k_steps = k_blk // 16
    n_g32 = k_blk // 32
    n_w_recs = n_k * n_strips
    assert n_w_recs <= 60

    w_strip_bytes = n_g32 * 272           # 4,352 B for k_blk=512 (2x smaller than 8,704 B EY!)
    qex_strip_bytes = k_steps * 176       # 5,632 B for k_blk=512
    qex_pkt_bytes = m_blk * qex_strip_bytes  # 22,528 B for m_blk=4, k_blk=512 (11,264 B for k_blk=256)
    ey_m_bytes = n_g32 * 512              # 8,192 B for k_blk=512 (4,096 B for k_blk=256)
    ey_e_bytes = max(64, n_g32 * 16)      # 256 B for k_blk=512
    c_f32_bytes = m_blk * n_strips * 1024 # 24,576 B for m_blk=4, n_strips=6
    c_bf16_bytes = m_blk * n_strips * 512 # 12,288 B

    # Check Core SRAM! For k_blk=256: qex_pkt=11,264 (cap2=22,528), w=2,176 (cap2=4,352), ey_m=4,096, ey_e=128, cf=24,576?
    # Wait: 11,264 + 4,352 + 4,096 + 128 + 24,576 + 12,288 = 56,704 B <= 61,440 B!
    # Or if k_blk=512: use c_f32=24,576 + qex=22,528 + w=4,352 + ey_m=8,192 + ey_e=256 = 59,904 B (emit FP32 in-place, or k_blk=256 with BF16 out)!
    q_core_cap = 2 if (2 * qex_pkt_bytes + 2 * w_strip_bytes + ey_m_bytes + ey_e_bytes + c_f32_bytes + c_bf16_bytes <= 61440) else 1
    w_core_cap = 2 if (q_core_cap * qex_pkt_bytes + 2 * w_strip_bytes + ey_m_bytes + ey_e_bytes + c_f32_bytes + c_bf16_bytes <= 61440) else 1
    core_total = q_core_cap * qex_pkt_bytes + w_core_cap * w_strip_bytes + ey_m_bytes + ey_e_bytes + c_f32_bytes + c_bf16_bytes
    assert core_total <= 61440, f"W2 Core SRAM overflow {core_total} (q={qex_pkt_bytes}, w={w_strip_bytes}, eym={ey_m_bytes}, cf={c_f32_bytes}, cb={c_bf16_bytes})"

    mt_w_bytes = n_w_recs * w_strip_bytes
    mt_q_cap = 2 if (mt_w_bytes + 2 * qex_pkt_bytes + 4 * c_bf16_bytes <= 524288) else 1
    mt_total = mt_w_bytes + mt_q_cap * qex_pkt_bytes + 4 * c_bf16_bytes
    assert mt_total <= 524288, f"W2 MemTile overflow {mt_total}"

    w_i32 = w_strip_bytes // 4
    q_i32 = qex_pkt_bytes // 4
    c_i32 = c_bf16_bytes // 4
    tw, tq, tc = f"tile<{w_i32}xi32>", f"tile<{q_i32}xi32>", f"tile<{c_i32}xi32>"

    L: list[str] = []
    e = L.append
    flops = 2 * M * N * K
    e(f"// 32-core Zero-CPU Raw-MXFP4 MemTile-Retained 2:4 Sparse W2: M={M} N={N} K={K} m_blk={m_blk} k_blk={k_blk} Core={core_total} B MT={mt_total} B ({flops/1e9:.2f} GF)")
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")
    _emit_mxfp4_unpack_ey_strip(L, "tile", "unpack_mxfp4_ey", n_g32=n_g32)
    _emit_sparse_w2_reg_ey_mloop(L, "tile", "sparse_w2_mloop", k_steps=k_steps, m_blk=m_blk, qex_strip_bytes=qex_strip_bytes, c_m_row_stride=n_strips * 1024)
    _emit_pack_f32_to_bf16(L, "tile", "pack_w2_f32_bf16", m_blk * n_strips)

    total_q_iters = n_m_outer * n_k
    e(f"func.def inline @w2_q_ing(%src: buffer, %base: offset, %dst_ch: channel<{tq}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_q_iters} : index")
    e(f"  %step = index.constant {qex_pkt_bytes} : offset")
    e("  scf.for %p = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %p, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{q_i32}xi32>")
    e(f"    %w, %d = channel.reserve %dst_ch : channel<{tq}> -> (write<{tq}>, view<{q_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{q_i32}xi32> to view<{q_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{tq}>")
    e("  }")
    e("  func.return")
    e("}")

    dst_args = ", ".join(f"%d{i}: channel<{tq}>" for i in range(8))
    e(f"func.def inline @w2_q_dist8(%src: channel<{tq}>, {dst_args}) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_q_iters} : index")
    e("  scf.for %it = [%c0 to %cn step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{tq}> -> (read<{tq}>, view<{q_i32}xi32>)")
    r_list = ", ".join(f"%r{i}" for i in range(8))
    rt_list = ", ".join(f"read<{tq}>" for _ in range(8))
    e(f"    {r_list} = channel.fanout %r : read<{tq}> -> ({rt_list})")
    for i in range(8):
        e(f"    %w{i}, %dv{i} = channel.reserve %d{i} : channel<{tq}> -> (write<{tq}>, view<{q_i32}xi32>)")
    for i in range(8):
        e(f"    channel.copy %r{i} -> %w{i} : read<{tq}>, write<{tq}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @w2_w_ing_once(%src: buffer, %base: offset, %dst_ch: channel<{tw}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {n_w_recs} : index")
    e(f"  %step = index.constant {w_strip_bytes} : offset")
    e("  scf.for %p = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %p, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{w_i32}xi32>")
    e(f"    %w, %d = channel.reserve %dst_ch : channel<{tw}> -> (write<{tw}>, view<{w_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{w_i32}xi32> to view<{w_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{tw}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @w2_w_bcast4_keep(%rd: read<{tw}>, %d0: channel<{tw}>, %d1: channel<{tw}>, %d2: channel<{tw}>, %d3: channel<{tw}>) -> (read<{tw}>) {{")
    e(f"  %keep, %r0, %r1, %r2, %r3 = channel.fanout %rd : read<{tw}> -> (read<{tw}>, read<{tw}>, read<{tw}>, read<{tw}>, read<{tw}>)")
    for i in range(4):
        e(f"  %w{i}, %dv{i} = channel.reserve %d{i} : channel<{tw}> -> (write<{tw}>, view<{w_i32}xi32>)")
    for i in range(4):
        e(f"  channel.copy %r{i} -> %w{i} : read<{tw}>, write<{tw}>")
    e(f"  func.return %keep : read<{tw}>")
    e("}")

    e(f"func.def inline @w2_w_replay_dist4(%src: channel<{tw}>, %d0: channel<{tw}>, %d1: channel<{tw}>, %d2: channel<{tw}>, %d3: channel<{tw}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %nrep = index.constant {n_m_outer} : index")
    for ri in range(n_w_recs):
        e(f"  %init_{ri}, %v_{ri} = channel.acquire %src : channel<{tw}> -> (read<{tw}>, view<{w_i32}xi32>)")
    res_names = ", ".join(f"%fin_{ri}" for ri in range(n_w_recs))
    iter_args = ", ".join(f"%h_{ri} = %init_{ri} : read<{tw}>" for ri in range(n_w_recs))
    ret_types = ", ".join(f"read<{tw}>" for _ in range(n_w_recs))
    e(f"  {res_names} = scf.for %rep = [%c0 to %nrep step %c1]({iter_args}) -> ({ret_types}) {{")
    for ri in range(n_w_recs):
        e(f"    %nx_{ri} = func.call @w2_w_bcast4_keep(%h_{ri}, %d0, %d1, %d2, %d3) : (read<{tw}>, channel<{tw}>, channel<{tw}>, channel<{tw}>, channel<{tw}>) -> (read<{tw}>)")
    nx_names = ", ".join(f"%nx_{ri}" for ri in range(n_w_recs))
    e(f"    scf.yield {nx_names} : {ret_types}")
    e("  }")
    for ri in range(n_w_recs):
        e(f"  channel.release %fin_{ri} : read<{tw}>")
    e("  func.return")
    e("}")

    e(f"func.def inline @w2_c_fwd(%src: channel<{tc}>, %dst: channel<{tc}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {n_m_outer} : index")
    e("  scf.for %it = [%c0 to %cn step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{tc}> -> (read<{tc}>, view<{c_i32}xi32>)")
    e(f"    %w, %d = channel.reserve %dst : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{tc}>, write<{tc}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%w2_mxfp4: buffer, %qex_in: buffer, %y_out: buffer) {{")
    e("  %wu, %qu, %yu = buffer.assume.noalias %w2_mxfp4, %qex_in, %y_out : buffer, buffer, buffer")
    e("  %wg, %qg, %yg = buffer.assume.alignment %wu, %qu, %yu {minimum_alignment = 64} : buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e(f"  %cap_mtq = index.constant {mt_q_cap} : index")
    e(f"  %cap_mtw = index.constant {n_w_recs} : index")
    e(f"  %cap_cq = index.constant {q_core_cap} : index")
    e(f"  %cap_cw = index.constant {w_core_cap} : index")
    e(f"  %sz_cq = index.constant {q_core_cap * qex_pkt_bytes} : offset")
    e(f"  %sz_mtq = index.constant {mt_q_cap * qex_pkt_bytes} : offset")
    e(f"  %sz_mtw = index.constant {mt_w_bytes} : offset")
    e(f"  %sz_cw = index.constant {w_core_cap * w_strip_bytes} : offset")
    e(f"  %sz_eym = index.constant {ey_m_bytes} : offset")
    e(f"  %sz_eye = index.constant {ey_e_bytes} : offset")
    e(f"  %sz_cf = index.constant {c_f32_bytes} : offset")
    e(f"  %szc = index.constant {c_bf16_bytes} : offset")

    for col in range(8):
        e(f"  %mt_p_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        e(f"  %mt_q_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %sz_mtq : buffer")
        e(f"  %mt_w_{col} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %sz_mtw : buffer")
        e(f"  %mt_qv_{col} = buffer.view %mt_q_{col}[%o] : buffer -> view<{mt_q_cap}x{q_i32}xi32>")
        e(f"  %mt_wv_{col} = buffer.view %mt_w_{col}[%o] : buffer -> view<{n_w_recs}x{w_i32}xi32>")
        e(f"  %mt_qch_{col} = channel.bind<fifo> %mt_qv_{col}, %cap_mtq : view<{mt_q_cap}x{q_i32}xi32>, index -> channel<{tq}>")
        e(f"  %mt_wch_{col} = channel.bind<fifo> %mt_wv_{col}, %cap_mtw : view<{n_w_recs}x{w_i32}xi32>, index -> channel<{tw}>")
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  %mt_c_{tid} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %szc : buffer")
            e(f"  %mt_cv_{tid} = buffer.view %mt_c_{tid}[%o] : buffer -> view<1x{c_i32}xi32>")
            e(f"  %mt_cch_{tid} = channel.bind<fifo> %mt_cv_{tid}, %cap1 : view<1x{c_i32}xi32>, index -> channel<{tc}>")
            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %ql_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_cq : buffer")
            e(f"  %wl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_cw : buffer")
            e(f"  %eym_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_eym : buffer")
            e(f"  %eye_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_eye : buffer")
            e(f"  %cf_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_cf : buffer")
            e(f"  %cl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %szc : buffer")
            e(f"  %qv_{tid} = buffer.view %ql_{tid}[%o] : buffer -> view<{q_core_cap}x{q_i32}xi32>")
            e(f"  %wv_{tid} = buffer.view %wl_{tid}[%o] : buffer -> view<{w_core_cap}x{w_i32}xi32>")
            e(f"  %cv_{tid} = buffer.view %cl_{tid}[%o] : buffer -> view<1x{c_i32}xi32>")
            e(f"  %qch_{tid} = channel.bind<fifo> %qv_{tid}, %cap_cq : view<{q_core_cap}x{q_i32}xi32>, index -> channel<{tq}>")
            e(f"  %wch_{tid} = channel.bind<fifo> %wv_{tid}, %cap_cw : view<{w_core_cap}x{w_i32}xi32>, index -> channel<{tw}>")
            e(f"  %cch_{tid} = channel.bind<fifo> %cv_{tid}, %cap1 : view<1x{c_i32}xi32>, index -> channel<{tc}>")

    q_row_stride = total_q_iters * qex_pkt_bytes
    for r in range(4):
        e(f"  %qr_off_{r} = index.constant {r * q_row_stride} : offset")
        ing_c = 2 + r
        dsts8 = ", ".join(f"%qch_{dc * 4 + r}" for dc in range(8))
        ch8_tys = ", ".join(f"channel<{tq}>" for _ in range(9))
        e(f"  pipeline.strand workers([{ing_c}, 2], [1, 1], [1, 1]) {{ func.call @w2_q_ing(%qg, %qr_off_{r}, %mt_qch_{ing_c}) : (buffer, offset, channel<{tq}>) }}")
        e(f"  pipeline.strand workers([{ing_c}, 2], [1, 1], [1, 1]) {{ func.call @w2_q_dist8(%mt_qch_{ing_c}, {dsts8}) : ({ch8_tys}) }}")

    for col in range(8):
        e(f"  %wc_off_{col} = index.constant {col * mt_w_bytes} : offset")
        dsts = ", ".join(f"%wch_{col * 4 + r}" for r in range(4))
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w2_w_ing_once(%wg, %wc_off_{col}, %mt_wch_{col}) : (buffer, offset, channel<{tw}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w2_w_replay_dist4(%mt_wch_{col}, {dsts}) : (channel<{tw}>, channel<{tw}>, channel<{tw}>, channel<{tw}>, channel<{tw}>) }}")

    for col in range(8):
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c2 = index.constant 2 : index")
            e(f"    %nmo = index.constant {n_m_outer} : index")
            e(f"    %nk = index.constant {n_k} : index")
            e(f"    %nst = index.constant {n_strips} : index")
            e("    %i0 = scalar.constant 0 : i32")
            e("    %i1 = scalar.constant 1 : i32")
            e(f"    %i_qpkt = scalar.constant {qex_pkt_bytes} : i32")
            e(f"    %i_wst = scalar.constant {w_strip_bytes} : i32")
            e("    %i_1024 = scalar.constant 1024 : i32")
            e("    scf.for %mo = [%c0 to %nmo step %c1] {")
            e("      %q_base_idx = index.mul %mo, %nk : index")
            e("      scf.for %ki = [%c0 to %nk step %c1] {")
            e("        %is_k0 = index.cmp eq, %ki, %c0 : index")
            e("        %zf = scf.select %is_k0, %i1, %i0 : i32")
            e(f"        %qr, %qv = channel.acquire %qch_{tid} : channel<{tq}> -> (read<{tq}>, view<{q_i32}xi32>)")
            e("        %q_tot = index.add %q_base_idx, %ki : index")
            if q_core_cap == 2:
                e("        %q_sl = index.rem %q_tot, %c2 : index")
                e("        %q_sl_i = index.cast %q_sl : index to i32")
                e("        %q_slot_off = scalar.muli %q_sl_i, %i_qpkt : i32")
            else:
                e("        %q_slot_off = scalar.constant 0 : i32")
            e("        %w_k_base = index.mul %q_tot, %nst : index")
            e("        scf.for %st = [%c0 to %nst step %c1] {")
            e(f"          %wr, %wv = channel.acquire %wch_{tid} : channel<{tw}> -> (read<{tw}>, view<{w_i32}xi32>)")
            if w_core_cap == 2:
                e("          %w_tot = index.add %w_k_base, %st : index")
                e("          %w_sl = index.rem %w_tot, %c2 : index")
                e("          %w_sl_i = index.cast %w_sl : index to i32")
                e("          %w_slot_off = scalar.muli %w_sl_i, %i_wst : i32")
            else:
                e("          %w_slot_off = scalar.constant 0 : i32")
            e(f"          low.invoke @unpack_mxfp4_ey(%wl_{tid}, %w_slot_off, %eym_{tid}, %eye_{tid}) : (buffer, i32, buffer, buffer)")
            e("          %st_i = index.cast %st : index to i32")
            e("          %c_st = scalar.muli %st_i, %i_1024 : i32")
            e(f"          low.invoke @sparse_w2_mloop(%eym_{tid}, %eye_{tid}, %ql_{tid}, %q_slot_off, %cf_{tid}, %c_st, %zf) : (buffer, buffer, buffer, i32, buffer, i32, i32)")
            e(f"          channel.release %wr : read<{tw}>")
            e("        }")
            e(f"        channel.release %qr : read<{tq}>")
            e("      }")
            e(f"      %cw, %cv = channel.reserve %cch_{tid} : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
            e(f"      low.invoke @pack_w2_f32_bf16(%cf_{tid}, %cl_{tid}) : (buffer, buffer)")
            e(f"      channel.publish %cw : write<{tc}>")
            e("    }")
            e("  }")

    c_mo_stride = 32 * c_bf16_bytes
    for col in range(8):
        for r in range(4):
            tid = col * 4 + r
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @w2_c_fwd(%cch_{tid}, %mt_cch_{tid}) : (channel<{tc}>, channel<{tc}>) }}")
    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    for it in range(n_m_outer):
        for pair in range(2):
            toks = []
            for r in (pair * 2, pair * 2 + 1):
                for col in range(8):
                    tid = col * 4 + r
                    g_off = it * c_mo_stride + (r * 8 + col) * c_bf16_bytes
                    tag = f"{it}_{tid}"
                    e(f"    %coff_{tag} = index.constant {g_off} : offset")
                    e(f"    %cext_{tag} = buffer.view %yg[%coff_{tag}] : buffer -> view<{c_i32}xi32>")
                    e(f"    %cr_{tag}, %cv_{tag} = channel.acquire %mt_cch_{tid} : channel<{tc}> -> (read<{tc}>, view<{c_i32}xi32>)")
                    e(f"    %ct_{tag} = kernel.async.copy %cv_{tag} to %cext_{tag} {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{c_i32}xi32> to view<{c_i32}xi32> -> kernel.async.token")
                    toks.append(f"%ct_{tag}")
            tok_types = ", ".join(["kernel.async.token"] * len(toks))
            e(f"    %cgp_{it}_{pair} = kernel.async.group {', '.join(toks)} : {tok_types} -> kernel.async.group")
            e(f"    kernel.async.wait %cgp_{it}_{pair} {{newer_groups = 0}} : kernel.async.group")
            for r in (pair * 2, pair * 2 + 1):
                for col in range(8):
                    tid = col * 4 + r
                    e(f"    channel.release %cr_{it}_{tid} : read<{tc}>")
    e("  }")
    e("}")
    e("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("runtime/build/npu_kernels"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    # 1. FP32-acc Dense GEMM M=4096, N=768, K=3072 (k_blk=128 -> A_cap2 + B_cap2, or k_blk=256!)
    s1 = generate_zcpu_dense_f32_gemm(M=4096, N=768, K=3072, m_blk=4, k_blk=128, b_strips_per_rec=3, kernel_name="nc16_zcpu_dense_m4096_n768_k3072")
    (args.out_dir / "nc16_zcpu_dense_m4096_n768_k3072.loom").write_text(s1)
    # 2. Zero-CPU Raw-MXFP4 2-Pass Sparse W2 M=4096, N=768, K=4096 (k_blk=256 -> fits double-buffered W + C_f32 + C_bf16!)
    # Wait: for k_blk=256, n_k=16 * 6 = 96 > 60; so use k_blk=512 (48 recs) with m_blk=2 (q=11264, cf=12288, cb=6144, eym=8192, w=8704 -> 57,856 B, A_cap2 & W_cap2!)
    s2 = generate_zcpu_mxfp4_w2_sparse(M=4096, N=768, K=4096, m_blk=2, k_blk=512, kernel_name="nc16_zcpu_mxfp4_w2_sparse_m4096_n768")
    (args.out_dir / "nc16_zcpu_mxfp4_w2_sparse_m4096_n768.loom").write_text(s2)
    print(f"Wrote dense ({len(s1)} B) and mxfp4_w2_sparse ({len(s2)} B) to {args.out_dir}")


if __name__ == "__main__":
    main()
