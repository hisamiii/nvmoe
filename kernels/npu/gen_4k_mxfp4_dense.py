#!/usr/bin/env python3
"""32-Core AIE2P Wide-N=2048 MXFP4 Weight-Stationary Dense GEMM (K=3072, 0 B CPU weight touch!).

Breaks the N=1024 bfp16ebs8 MemTile wall (2x wider N=2048, -38% total DRAM!) by storing raw
MXFP4 weights (4.25 b/wt = 417,792 B/MemTile for full N=2048 x K=3072!) in MemTile and
dequantizing on-core via vunpack.u4.to.u8x64 + 13-op branchless VEC E2M1 -> bfp.mantissas/exponents!

Architecture (VShare A-share, 0 ERT, a_core_cap=2, b_core_cap=2, mt_a_cap=2, mt_c_cap=2):
  - N=2048 (n_strips=16, half_strips=8 per ev/od), K=3072 (k_blk=256, n_k=12, spr=2 -> 48 recs/half!)
  - m_blk=2 (M_tile=128 -> each ev/od core computes 4 M-strips = 64 tokens per unpacked weight strip!)
  - Core SRAM: A(18,432) + B_raw(8,704) + B_unp(4,224) + C(16,384) = 47,744 B <= 64,000 B!
  - MemTile SRAM: B_raw(417,792) + A(18,432) + C(65,536) = 501,760 B <= 524,288 B!
  - Includes `skip_unpack_for_ablation=True` mode to isolate pure MXFP4 dequant cycle overhead vs MACs!
"""
from __future__ import annotations

import pathlib
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gen_npu_prefill_bridge as gb
import gen_zero_cpu_mxfp4 as gz
import gen_4k_dense_sparse as gds

K_BLK = 256
K_STEPS = K_BLK // 8        # 32
N_K32 = K_BLK // 32         # 8
M_BLK = 2
SPR = 2                     # 2 strips (32 N-cols) per MXFP4 B record -> 48 records/half for N=2048, K=3072!
STRIP_RAW_BYTES = (16 * K_BLK // 2) + (16 * K_BLK // 32)  # 2,048 + 128 = 2,176 B
B_REC_BYTES = SPR * STRIP_RAW_BYTES                        # 4,352 B
STRIP_UNP_BYTES = (16 * K_BLK) + (16 * K_BLK // 32)       # 4,096 + 128 = 4,224 B
A_STRIP_BYTES = K_STEPS * 144                              # 4,608 B
A_PKT_BYTES = M_BLK * A_STRIP_BYTES                        # 9,216 B


def pack_mxfp4_dense_b_split(
    nibs_nxk: np.ndarray,
    scales_nxk32: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack raw MXFP4 weights [N=2048, K=3072] into (bev, bod) halves for VShare A-share + exact FP32 dq.

    Per half layout: [8_col, n_k=12, n_grp=4, spr=2, STRIP_RAW_BYTES=2176] where each strip is:
      - nibbles: [n_k32=8, 4_k8, 2_nh, 8_n, 4 B] = 2,048 B
      - scales : [n_k32=8, 2_nh, 8_n]            = 128 B
    """
    N, K = nibs_nxk.shape
    assert N == 2048 and K == 3072 and scales_nxk32.shape == (N, K // 32)
    n_k = K // K_BLK  # 12
    n_grp = 4         # half_strips(8) // spr(2)
    packed = gz.pack_raw_mxfp4_nibbles_le(nibs_nxk)  # [2048, 1536]
    # [8_col, 2_eo, n_grp=4, spr=2, 2_nh, 8_n, n_k=12, n_k32=8, 4_k8, 4_B]
    nb = packed.reshape(8, 2, n_grp, SPR, 2, 8, n_k, N_K32, 4, 4)
    sc = scales_nxk32.reshape(8, 2, n_grp, SPR, 2, 8, n_k, N_K32)
    out = []
    for eo in (0, 1):
        # -> [8_col, n_k, n_grp, spr, n_k32, 4_k8, 2_nh, 8_n, 4_B]
        n_h = nb[:, eo].transpose(0, 5, 1, 2, 6, 7, 3, 4, 8).reshape(8, n_k, n_grp, SPR, -1)
        # -> [8_col, n_k, n_grp, spr, n_k32, 2_nh, 8_n]
        s_h = sc[:, eo].transpose(0, 5, 1, 2, 6, 3, 4).reshape(8, n_k, n_grp, SPR, -1)
        out.append(np.ascontiguousarray(np.concatenate([n_h, s_h], axis=-1)).ravel())
    w_dq = gz.mxfp4_to_f32_exact(nibs_nxk, scales_nxk32)
    return out[0], out[1], w_dq


def _emit_padda_const(e, base_reg: str, out_reg: str, delta: int, tag: str) -> None:
    assert delta % 64 == 0 and delta >= 0
    cur = f"%pa_{tag}_0"
    e(f"  {cur} = copy {base_reg} : reg<aie2p.ep> -> reg<aie2p.ep>")
    rem, idx = delta, 0
    while rem >= 512:
        nxt = f"%pa_{tag}_{idx + 1}"
        e(f"  {nxt} = padda.modifier {cur}, %m512")
        cur, rem, idx = nxt, rem - 512, idx + 1
    while rem >= 64:
        nxt = f"%pa_{tag}_{idx + 1}"
        e(f"  {nxt} = padda.modifier {cur}, %m64")
        cur, rem, idx = nxt, rem - 64, idx + 1
    e(f"  {out_reg} = copy {cur} : reg<aie2p.ep> -> reg<aie2p.ep>")


def _emit_unpack_strip_256(lines: list[str], core_sym: str) -> None:
    """Unpack 1 raw MXFP4 strip (16 N x 256 K = 2,176 B) into 4,224 B SRAM staging buffer.
    dst[0..4095]   : 64 x 64 B aligned signed int8 mantissas (32 k-steps x 2 halves)
    dst[4096..4223]: 32 x u32 pre-biased E8M0+2 packed exponents (8 scale groups x 4 u32)
    """
    e = lines.append
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @unpack_mxfp4_strip_k256("
        "%w_base: reg<aie2p.ep>, %w_off: reg<aie2p.er>, %dst_ptr: reg<aie2p.ep>) asm {"
    )
    gz._emit_e2m1_vec_consts(e)
    e("  %c_eadd = mov.i32 33686018")  # 0x02020202
    e("  %wm = mov.modifier %w_off")
    e("  %w_ptr = padda.modifier %w_base, %wm")
    e("  %m512 = mova.modifier 512")
    e("  %m64 = mova.modifier 64")
    e("  %m128 = mova.modifier 128")
    e("  %m16 = mova.modifier 16")
    _emit_padda_const(e, "%w_ptr", "%sc_in0", 2048, "wsci")
    _emit_padda_const(e, "%dst_ptr", "%sc_out0", 4096, "wsco")
    e("  %wp_0 = copy %w_ptr : reg<aie2p.ep> -> reg<aie2p.ep>")
    e("  %mp_0 = copy %dst_ptr : reg<aie2p.ep> -> reg<aie2p.ep>")
    e(f"  %nkg = mova.i32 {N_K32}")
    e(
        "  low.br ^u_loop(%nkg: reg<aie2p.er>, %wp_0: reg<aie2p.ep>, %mp_0: reg<aie2p.ep>, "
        "%sc_in0: reg<aie2p.ep>, %sc_out0: reg<aie2p.ep>)"
    )
    e(
        "^u_loop(%rem: reg<aie2p.er>, %wp: reg<aie2p.ep>, %mp: reg<aie2p.ep>, "
        "%sci: reg<aie2p.ep>, %sco: reg<aie2p.ep>):"
    )
    e("  low.cond_br %rem, ^u_body, ^u_exit : reg<aie2p.er>")
    e("^u_body:")
    for wi in range(4):
        e(f"  %si_{wi} = mov.static-address-index {wi * 4}")
        e(f"  %s_{wi} = lda.i32.index %sci, %si_{wi}")
        e(f"  %e_{wi} = add.nc %s_{wi}, %c_eadd")
        e(f"  st %e_{wi}, %sco, {wi * 4}")
    w_cur, m_cur = "%wp", "%mp"
    for ks in range(4):
        e(f"  %pk0_{ks} = vlda.256.i8x32 {w_cur}, 0")
        e(f"  %pk1_{ks} = vlda.256.i8x32 {w_cur}, 32")
        e(f"  %wn_{ks} = padda.modifier {w_cur}, %m64")
        w_cur = f"%wn_{ks}"
        gz._emit_e2m1_vec64_decode(e, f"u{ks}_0", f"%pk0_{ks}", f"%mn0_{ks}")
        e(f"  vst.512.i8x64 %mn0_{ks}, {m_cur}, 0")
        gz._emit_e2m1_vec64_decode(e, f"u{ks}_1", f"%pk1_{ks}", f"%mn1_{ks}")
        e(f"  vst.512.i8x64 %mn1_{ks}, {m_cur}, 64")
        e(f"  %mn_{ks} = padda.modifier {m_cur}, %m128")
        m_cur = f"%mn_{ks}"
    e("  %sci_n = padda.modifier %sci, %m16")
    e("  %sco_n = padda.modifier %sco, %m16")
    e("  %rem_n = add.nc.immediate %rem, -1")
    e(f"  low.br ^u_loop(%rem_n: reg<aie2p.er>, {w_cur}: reg<aie2p.ep>, {m_cur}: reg<aie2p.ep>, %sci_n: reg<aie2p.ep>, %sco_n: reg<aie2p.ep>)")
    e("^u_exit:")
    e("  return")
    e("}")
    e("")


def _emit_dense_mma_unpacked_k256(lines: list[str], core_sym: str, fn_name: str, is_mmul: bool) -> None:
    """Unrolled m_blk=2 x k_blk=256 dense MMA reading pre-unpacked SRAM mant[64x64B]+exp[32xu32] -> BF16 C!"""
    c_m_row_stride = 8 * 512  # half_strips=8 * 512 B = 4,096 B
    e = lines.append
    e(
        f"low.func.def noinline target<amd.xdna.aie2p.core>(@{core_sym}) @{fn_name}("
        "%a_base: reg<aie2p.ep>, %a_slot_off: reg<aie2p.er>, "
        "%u_ptr: reg<aie2p.ep>, "
        "%c_base: reg<aie2p.ep>, %c_st_off: reg<aie2p.er>) asm {"
    )
    e("  set.rounding 12")
    e("  %am = mov.modifier %a_slot_off")
    e("  %ap_cur0 = padda.modifier %a_base, %am")
    e("  %cm = mov.modifier %c_st_off")
    e("  %cp_cur0 = padda.modifier %c_base, %cm")
    e("  %ctrl = mova.i32 780")
    e("  %m512 = mova.modifier 512")
    e("  %m64 = mova.modifier 64")
    e("  %m128 = mova.modifier 128")
    e(f"  %r_sb = mov.i32 {A_STRIP_BYTES}")
    e("  %m_sb = mov.modifier %r_sb")
    e(f"  %rc_m = mov.i32 {c_m_row_stride}")
    e("  %mc_m = mov.modifier %rc_m")
    _emit_padda_const(e, "%u_ptr", "%sc_ptr", 4096, "usc")

    for m in range(M_BLK):
        e(f"  %ap_sv{m} = copy %ap_cur{m} : reg<aie2p.ep> -> reg<aie2p.ep>")
        e(f"  %cp_sv{m} = copy %cp_cur{m} : reg<aie2p.ep> -> reg<aie2p.ep>")
        if m + 1 < M_BLK:
            e(f"  %ap_cur{m+1} = padda.modifier %ap_cur{m}, %m_sb")
            e(f"  %cp_cur{m+1} = padda.modifier %cp_cur{m}, %mc_m")

    for m in range(M_BLK):
        e(f"  %a_u{m} = copy %ap_sv{m} : reg<aie2p.ep> -> reg<aie2p.ep>")
        e(f"  %m_u{m} = copy %u_ptr : reg<aie2p.ep> -> reg<aie2p.ep>")
        e(f"  %ap_i{m} = mov.load-fifo.pointer %a_u{m}")
        e(f"  %apos_i{m} = mova.fifo.position 0")
        e(f"  %ap_{m}_0, %af_{m}_0, %apos_{m}_0 = vlda.fill.512.empty %ap_i{m}, %apos_i{m}")
        if not is_mmul:
            for ti in range(4):
                o0 = ti * 128
                e(f"  %cb_{m}_{ti}_lo = vlda.512.bf16x32 %cp_sv{m}, {o0}")
                e(f"  %cb_{m}_{ti}_hi = vlda.512.bf16x32 %cp_sv{m}, {o0 + 64}")
                e(f"  %cf_{m}_{ti}_lo = vconv.fp32.bf16 %cb_{m}_{ti}_lo")
                e(f"  %cf_{m}_{ti}_hi = vconv.fp32.bf16 %cb_{m}_{ti}_hi")
                e(f"  %c_{m}_{ti}_init = concat(%cf_{m}_{ti}_lo, %cf_{m}_{ti}_hi) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")

        cap, caf, capos = f"%ap_{m}_0", f"%af_{m}_0", f"%apos_{m}_0"
        m_cur = f"%m_u{m}"
        exps: dict[int, tuple[str, str, str, str]] = {}

        def load_s(s: int):
            nonlocal cap, caf, capos, m_cur
            t = f"{m}_{s}"
            kg = s // 4
            if kg not in exps:
                off = kg * 16
                e(f"  %si_{m}_{kg}_0 = mov.static-address-index {off}")
                e(f"  %si_{m}_{kg}_1 = mov.static-address-index {off + 4}")
                e(f"  %si_{m}_{kg}_2 = mov.static-address-index {off + 8}")
                e(f"  %si_{m}_{kg}_3 = mov.static-address-index {off + 12}")
                e(f"  %e0l_{m}_{kg} = lda.i32.index %sc_ptr, %si_{m}_{kg}_0")
                e(f"  %e0h_{m}_{kg} = lda.i32.index %sc_ptr, %si_{m}_{kg}_1")
                e(f"  %e1l_{m}_{kg} = lda.i32.index %sc_ptr, %si_{m}_{kg}_2")
                e(f"  %e1h_{m}_{kg} = lda.i32.index %sc_ptr, %si_{m}_{kg}_3")
                exps[kg] = (f"%e0l_{m}_{kg}", f"%e0h_{m}_{kg}", f"%e1l_{m}_{kg}", f"%e1h_{m}_{kg}")
            e0l, e0h, e1l, e1h = exps[kg]
            e(f"  %bm0_{t} = vldb.512.i8x64 {m_cur}, 0")
            e(f"  %bm1_{t} = vldb.512.i8x64 {m_cur}, 64")
            if s + 1 < K_STEPS:
                e(f"  %mn_{t} = padda.modifier {m_cur}, %m128")
                m_cur = f"%mn_{t}"
            aop0 = "vlda.pop.bfp16ebs8.buffered64" if (s % 4 == 0) else "vlda.pop.bfp16ebs8"
            e(f"  %a0_{t}, %ap0_{t}, %af0_{t}, %apos0_{t} = {aop0} {cap}, {caf}, {capos}")
            e(f"  %a1_{t}, %ap1_{t}, %af1_{t}, %apos1_{t} = vlda.pop.bfp16ebs8 %ap0_{t}, %af0_{t}, %apos0_{t}")
            cap, caf, capos = f"%ap1_{t}", f"%af1_{t}", f"%apos1_{t}"
            if s % 4 == 3 and s + 1 < K_STEPS:
                e(f"  %afp_{t}, %aff_{t}, %afpos_{t} = vlda.fill.512 {cap}, {caf}, {capos}")
                cap, caf, capos = f"%afp_{t}", f"%aff_{t}", f"%afpos_{t}"
            e(f"  %bx0a_{t} = bfp.mantissas.from.vector512 %bm0_{t}")
            e(f"  %bx0b_{t} = bfp.exponents.low32.from.scalar {e0l}, %bx0a_{t}")
            e(f"  %b0_{t} = bfp.exponents.high32.from.scalar {e0h}, %bx0b_{t}")
            e(f"  %bx1a_{t} = bfp.mantissas.from.vector512 %bm1_{t}")
            e(f"  %bx1b_{t} = bfp.exponents.low32.from.scalar {e1l}, %bx1a_{t}")
            e(f"  %b1_{t} = bfp.exponents.high32.from.scalar {e1h}, %bx1b_{t}")
            return f"%a0_{t}", f"%a1_{t}", f"%b0_{t}", f"%b1_{t}"

        buf = {0: load_s(0), 1: load_s(1)}
        c00, c01, c10, c11 = (f"%c_{m}_0_init", f"%c_{m}_1_init", f"%c_{m}_2_init", f"%c_{m}_3_init") if not is_mmul else ("", "", "", "")
        for s in range(K_STEPS):
            if s + 2 < K_STEPS:
                buf[s + 2] = load_s(s + 2)
            a0, a1, b0, b1 = buf.pop(s)
            if is_mmul and s == 0:
                e(f"  %c00_{m}_{s} = mmul.bfp16ebs8.m8n8k8 {a0}, {b0}, %ctrl")
                e(f"  %c01_{m}_{s} = mmul.bfp16ebs8.m8n8k8 {a0}, {b1}, %ctrl")
                e(f"  %c10_{m}_{s} = mmul.bfp16ebs8.m8n8k8 {a1}, {b0}, %ctrl")
                e(f"  %c11_{m}_{s} = mmul.bfp16ebs8.m8n8k8 {a1}, {b1}, %ctrl")
            else:
                e(f"  %c00_{m}_{s} = mma.bfp16ebs8.m8n8k8 {c00}, {a0}, {b0}, %ctrl")
                e(f"  %c01_{m}_{s} = mma.bfp16ebs8.m8n8k8 {c01}, {a0}, {b1}, %ctrl")
                e(f"  %c10_{m}_{s} = mma.bfp16ebs8.m8n8k8 {c10}, {a1}, {b0}, %ctrl")
                e(f"  %c11_{m}_{s} = mma.bfp16ebs8.m8n8k8 {c11}, {a1}, {b1}, %ctrl")
            c00, c01, c10, c11 = f"%c00_{m}_{s}", f"%c01_{m}_{s}", f"%c10_{m}_{s}", f"%c11_{m}_{s}"
        for ti, cv in enumerate([c00, c01, c10, c11]):
            o0 = ti * 128
            e(f"  %co_{m}_{ti}_lo = slice {cv}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
            e(f"  %co_{m}_{ti}_hi = slice {cv}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
            e(f"  %bo_{m}_{ti}_lo = vconv.bf16.fp32 %co_{m}_{ti}_lo")
            e(f"  %bo_{m}_{ti}_hi = vconv.bf16.fp32 %co_{m}_{ti}_hi")
            e(f"  vst.512.bf16x32 %bo_{m}_{ti}_lo, %cp_sv{m}, {o0}")
            e(f"  vst.512.bf16x32 %bo_{m}_{ti}_hi, %cp_sv{m}, {o0 + 64}")
    e("  return")
    e("}")
    e("")


def generate_4k_mxfp4_dense_n2048(
    M: int = 32768,
    kernel_name: str = "nc16_4k_mxfp4_dense_m32768_n2048_k3072",
    skip_unpack_for_ablation: bool = False,
) -> str:
    """32-Core N=2048, K=3072 MXFP4 Weight-Stationary Dense GEMM (0 ERT, a=2, b=2)."""
    N, K = 2048, 3072
    M_tile = 4 * M_BLK * 16  # 128
    assert M % M_tile == 0
    n_mo = M // M_tile
    n_k = K // K_BLK         # 12
    half_strips = 8
    n_grp = half_strips // SPR  # 4
    n_b_half_recs = n_k * n_grp  # 48!

    c_bf16_bytes = M_BLK * half_strips * 2 * 512  # 16,384 B
    mt_b_half_bytes = n_b_half_recs * B_REC_BYTES  # 208,896 B
    mt_b_bytes = 2 * mt_b_half_bytes               # 417,792 B
    core_tot = 2 * A_PKT_BYTES + 2 * B_REC_BYTES + STRIP_UNP_BYTES + c_bf16_bytes
    mt_tot = mt_b_bytes + 2 * A_PKT_BYTES + 4 * c_bf16_bytes
    assert core_tot <= 64000 and mt_tot <= 524288

    a_i32 = A_PKT_BYTES // 4
    b_i32 = B_REC_BYTES // 4
    c_i32 = c_bf16_bytes // 4
    ta, tb, tc = f"tile<{a_i32}xi32>", f"tile<{b_i32}xi32>", f"tile<{c_i32}xi32>"
    total_a_iters = n_mo * n_k

    L: list[str] = []
    e = L.append
    e(
        f"// 32-core MXFP4 Dense N=2048 K=3072: M={M} (m_blk=2x{n_mo}) skip_unp={skip_unpack_for_ablation} "
        f"Core={core_tot}B (a=2,b=2) MT={mt_tot}B"
    )
    e("aie2p.target<core> @tile")
    e("aie2p.target<array> @array_8col")
    e("")

    gds._emit_memcpy_512(L, "tile", "v3_copy_c", c_bf16_bytes)
    if not skip_unpack_for_ablation:
        _emit_unpack_strip_256(L, "tile")
    _emit_dense_mma_unpacked_k256(L, "tile", "v3_uk_mmul", is_mmul=True)
    _emit_dense_mma_unpacked_k256(L, "tile", "v3_uk_acc", is_mmul=False)

    # DMA helpers
    e(f"func.def inline @v3_a_ing(%src: buffer, %base: offset, %dst: channel<{ta}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_a_iters} : index")
    e(f"  %step = index.constant {A_PKT_BYTES} : offset")
    e("  scf.for %p = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %p, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{a_i32}xi32>")
    e(f"    %w, %d = channel.reserve %dst : channel<{ta}> -> (write<{ta}>, view<{a_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{a_i32}xi32> to view<{a_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{ta}>")
    e("  }")
    e("  func.return")
    e("}")

    dst8 = ", ".join(f"%d{i}: channel<{ta}>" for i in range(8))
    e(f"func.def inline @v3_a_dist8(%src: channel<{ta}>, {dst8}) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {total_a_iters} : index")
    e("  scf.for %it = [%c0 to %cn step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
    rs = ", ".join(f"%r{i}" for i in range(8))
    rts = ", ".join(f"read<{ta}>" for _ in range(8))
    e(f"    {rs} = channel.fanout %r : read<{ta}> -> ({rts})")
    for i in range(8):
        e(f"    %w{i}, %dv{i} = channel.reserve %d{i} : channel<{ta}> -> (write<{ta}>, view<{a_i32}xi32>)")
    for i in range(8):
        e(f"    channel.copy %r{i} -> %w{i} : read<{ta}>, write<{ta}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @v3_b_bcast2_keep(%rd: read<{tb}>, %d0: channel<{tb}>, %d1: channel<{tb}>) -> (read<{tb}>) {{")
    e(f"  %keep, %r0, %r1 = channel.fanout %rd : read<{tb}> -> (read<{tb}>, read<{tb}>, read<{tb}>)")
    e(f"  %w0, %dv0 = channel.reserve %d0 : channel<{tb}> -> (write<{tb}>, view<{b_i32}xi32>)")
    e(f"  %w1, %dv1 = channel.reserve %d1 : channel<{tb}> -> (write<{tb}>, view<{b_i32}xi32>)")
    e(f"  channel.copy %r0 -> %w0 : read<{tb}>, write<{tb}>")
    e(f"  channel.copy %r1 -> %w1 : read<{tb}>, write<{tb}>")
    e(f"  func.return %keep : read<{tb}>")
    e("}")

    e(f"func.def inline @v3_b_replay_dist2(%src: channel<{tb}>, %d0: channel<{tb}>, %d1: channel<{tb}>) {{")
    for ri in range(n_b_half_recs):
        e(f"  %init_{ri}, %v_{ri} = channel.acquire %src : channel<{tb}> -> (read<{tb}>, view<{b_i32}xi32>)")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %nrep = index.constant {n_mo} : index")
    res_names = ", ".join(f"%fin_{ri}" for ri in range(n_b_half_recs))
    iter_args = ", ".join(f"%h_{ri} = %init_{ri} : read<{tb}>" for ri in range(n_b_half_recs))
    ret_types = ", ".join(f"read<{tb}>" for _ in range(n_b_half_recs))
    e(f"  {res_names} = scf.for %rep = [%c0 to %nrep step %c1]({iter_args}) -> ({ret_types}) {{")
    for ri in range(n_b_half_recs):
        e(f"    %nx_{ri} = func.call @v3_b_bcast2_keep(%h_{ri}, %d0, %d1) : (read<{tb}>, channel<{tb}>, channel<{tb}>) -> (read<{tb}>)")
    e(f"    scf.yield {', '.join(f'%nx_{ri}' for ri in range(n_b_half_recs))} : {ret_types}")
    e("  }")
    for ri in range(n_b_half_recs):
        e(f"  channel.release %fin_{ri} : read<{tb}>")
    e("  func.return")
    e("}")

    e(f"func.def inline @v3_b_ing_flat(%src: buffer, %base: offset, %dst: channel<{tb}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {n_b_half_recs} : index")
    e(f"  %step = index.constant {B_REC_BYTES} : offset")
    e("  scf.for %p = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %p, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %src[%off] : buffer -> view<{b_i32}xi32>")
    e(f"    %w, %d = channel.reserve %dst : channel<{tb}> -> (write<{tb}>, view<{b_i32}xi32>)")
    e(f"    %t = kernel.async.copy %ext to %d {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{b_i32}xi32> to view<{b_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.publish %w : write<{tb}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @v3_c_pair_fwd(%src: channel<{tc}>, %dst: channel<{tc}>) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {2 * n_mo} : index")
    e("  scf.for %it = [%c0 to %cn step %c1] {")
    e(f"    %r, %v = channel.acquire %src : channel<{tc}> -> (read<{tc}>, view<{c_i32}xi32>)")
    e(f"    %w, %d = channel.reserve %dst : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
    e(f"    channel.copy %r -> %w : read<{tc}>, write<{tc}>")
    e("  }")
    e("  func.return")
    e("}")

    e(f"func.def inline @v3_c_pair_egress(%src: channel<{tc}>, %dst: buffer, %base: offset) {{")
    e("  %c0 = index.constant 0 : index")
    e("  %c1 = index.constant 1 : index")
    e(f"  %cn = index.constant {2 * n_mo} : index")
    e(f"  %step = index.constant {c_bf16_bytes} : offset")
    e("  scf.for %it = [%c0 to %cn step %c1] {")
    e("    %rel = index.scale %it, %step : index, offset -> offset")
    e("    %off = index.add %base, %rel : offset")
    e(f"    %ext = buffer.view %dst[%off] : buffer -> view<{c_i32}xi32>")
    e(f"    %r, %v = channel.acquire %src : channel<{tc}> -> (read<{tc}>, view<{c_i32}xi32>)")
    e(f"    %t = kernel.async.copy %v to %ext {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{c_i32}xi32> to view<{c_i32}xi32> -> kernel.async.token")
    e("    %g = kernel.async.group %t : kernel.async.token -> kernel.async.group")
    e("    kernel.async.wait %g {newer_groups = 0} : kernel.async.group")
    e(f"    channel.release %r : read<{tc}>")
    e("  }")
    e("  func.return")
    e("}")
    e("")

    e(f"pipeline.def<kernel> public retain target(@array_8col) @{kernel_name}() run(%a_in: buffer, %bev_in: buffer, %bod_in: buffer, %c_out: buffer) {{")
    e("  %au, %beu, %bou, %cu = buffer.assume.noalias %a_in, %bev_in, %bod_in, %c_out : buffer, buffer, buffer, buffer")
    e("  %ag, %beg, %bog, %cg = buffer.assume.alignment %au, %beu, %bou, %cu {minimum_alignment = 64} : buffer, buffer, buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e("  %cap2 = index.constant 2 : index")
    e(f"  %cap_mtbh = index.constant {n_b_half_recs} : index")
    e(f"  %sz_a2 = index.constant {2 * A_PKT_BYTES} : offset")
    e(f"  %sz_mtbh = index.constant {mt_b_half_bytes} : offset")
    e(f"  %sz_b2 = index.constant {2 * B_REC_BYTES} : offset")
    e(f"  %sz_bunp = index.constant {STRIP_UNP_BYTES} : offset")
    e(f"  %sz_c = index.constant {c_bf16_bytes} : offset")
    e(f"  %sz_mtc = index.constant {2 * c_bf16_bytes} : offset")
    e("  %sz_s = index.constant 4 : offset")

    for col in range(8):
        e(f"  %mtp_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        if 2 <= col <= 5:
            e(f"  %mt_a_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_a2 : buffer")
            e(f"  %mt_av_{col} = buffer.view %mt_a_{col}[%o] : buffer -> view<2x{a_i32}xi32>")
            e(f"  %mt_ach_{col} = channel.bind<fifo> %mt_av_{col}, %cap2 : view<2x{a_i32}xi32>, index -> channel<{ta}>")
        e(f"  %mt_bev_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_mtbh : buffer")
        e(f"  %mt_bod_{col} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_mtbh : buffer")
        e(f"  %mt_bevv_{col} = buffer.view %mt_bev_{col}[%o] : buffer -> view<{n_b_half_recs}x{b_i32}xi32>")
        e(f"  %mt_bodv_{col} = buffer.view %mt_bod_{col}[%o] : buffer -> view<{n_b_half_recs}x{b_i32}xi32>")
        e(f"  %mt_bevch_{col} = channel.bind<fifo> %mt_bevv_{col}, %cap_mtbh : view<{n_b_half_recs}x{b_i32}xi32>, index -> channel<{tb}>")
        e(f"  %mt_bodch_{col} = channel.bind<fifo> %mt_bodv_{col}, %cap_mtbh : view<{n_b_half_recs}x{b_i32}xi32>, index -> channel<{tb}>")
        for pair in range(2):
            pid = col * 2 + pair
            e(f"  %mt_cp_{pid} = buffer.alloca<workgroup> pool(%mtp_{col}) align(64) %sz_mtc : buffer")
            e(f"  %mt_cpv_{pid} = buffer.view %mt_cp_{pid}[%o] : buffer -> view<2x{c_i32}xi32>")
            e(f"  %mt_cpch_{pid} = channel.bind<fifo> %mt_cpv_{pid}, %cap2 : view<2x{c_i32}xi32>, index -> channel<{tc}>")

    for col in range(8):
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %al_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_a2 : buffer")
            e(f"  %bl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_b2 : buffer")
            e(f"  %bu_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_bunp : buffer")
            e(f"  %cl_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_c : buffer")
            e(f"  %sr_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_s : buffer")
            e(f"  %sd_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz_s : buffer")
            e(f"  %av_{tid} = buffer.view %al_{tid}[%o] : buffer -> view<2x{a_i32}xi32>")
            e(f"  %bv_{tid} = buffer.view %bl_{tid}[%o] : buffer -> view<2x{b_i32}xi32>")
            e(f"  %srv_{tid} = buffer.view %sr_{tid}[%o] : buffer -> view<1x1xi32>")
            e(f"  %sdv_{tid} = buffer.view %sd_{tid}[%o] : buffer -> view<1x1xi32>")
            e(f"  %ach_{tid} = channel.bind<fifo> %av_{tid}, %cap2 : view<2x{a_i32}xi32>, index -> channel<{ta}>")
            e(f"  %bch_{tid} = channel.bind<fifo> %bv_{tid}, %cap2 : view<2x{b_i32}xi32>, index -> channel<{tb}>")
            e(f"  %srch_{tid} = channel.bind<fifo> %srv_{tid}, %cap1 : view<1x1xi32>, index -> channel<tile<1xi32>>")
            e(f"  %sdch_{tid} = channel.bind<fifo> %sdv_{tid}, %cap1 : view<1x1xi32>, index -> channel<tile<1xi32>>")
            if (r & 1) == 0:
                e(f"  %cv_{tid} = buffer.view %cl_{tid}[%o] : buffer -> view<1x{c_i32}xi32>")
                e(f"  %cch_{tid} = channel.bind<fifo> %cv_{tid}, %cap1 : view<1x{c_i32}xi32>, index -> channel<{tc}>")

    a_row_stride = total_a_iters * A_PKT_BYTES
    ch8_tys = ", ".join(f"channel<{ta}>" for _ in range(9))
    for r in range(4):
        e(f"  %a_roff_{r} = index.constant {r * a_row_stride} : offset")
        ing_c = 2 + r
        dsts = ", ".join(f"%ach_{dc * 4 + r}" for dc in range(8))
        e(f"  pipeline.strand workers([{ing_c}, 2], [1, 1], [1, 1]) {{ func.call @v3_a_ing(%ag, %a_roff_{r}, %mt_ach_{ing_c}) : (buffer, offset, channel<{ta}>) }}")
        e(f"  pipeline.strand workers([{ing_c}, 2], [1, 1], [1, 1]) {{ func.call @v3_a_dist8(%mt_ach_{ing_c}, {dsts}) : ({ch8_tys}) }}")

    for col in range(8):
        t0, t1, t2, t3 = col * 4, col * 4 + 1, col * 4 + 2, col * 4 + 3
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @v3_b_replay_dist2(%mt_bevch_{col}, %bch_{t0}, %bch_{t2}) : (channel<{tb}>, channel<{tb}>, channel<{tb}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @v3_b_replay_dist2(%mt_bodch_{col}, %bch_{t1}, %bch_{t3}) : (channel<{tb}>, channel<{tb}>, channel<{tb}>) }}")

    pair_c_bytes = 2 * n_mo * c_bf16_bytes
    for col in range(8):
        for pair in range(2):
            pid = col * 2 + pair
            ev_tid = col * 4 + pair * 2
            e(f"  %c_poff_{pid} = index.constant {pid * pair_c_bytes} : offset")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @v3_c_pair_fwd(%cch_{ev_tid}, %mt_cpch_{pid}) : (channel<{tc}>, channel<{tc}>) }}")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @v3_c_pair_egress(%mt_cpch_{pid}, %cg, %c_poff_{pid}) : (channel<{tc}>, buffer, offset) }}")

    for col in (0, 1, 6, 7):
        e(f"  %b_off_{col} = index.constant {col * mt_b_half_bytes} : offset")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @v3_b_ing_flat(%beg, %b_off_{col}, %mt_bevch_{col}) : (buffer, offset, channel<{tb}>) }}")
        e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @v3_b_ing_flat(%bog, %b_off_{col}, %mt_bodch_{col}) : (buffer, offset, channel<{tb}>) }}")
    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    for ri in range(n_b_half_recs):
        toks, wrs = [], []
        for half_tag, gbuf, ch_pref in [("ev", "%beg", "%mt_bevch"), ("od", "%bog", "%mt_bodch")]:
            for col in (2, 3, 4, 5):
                g_off = col * mt_b_half_bytes + ri * B_REC_BYTES
                tag = f"b_{half_tag}_{ri}_{col}"
                e(f"    %boff_{tag} = index.constant {g_off} : offset")
                e(f"    %bext_{tag} = buffer.view {gbuf}[%boff_{tag}] : buffer -> view<{b_i32}xi32>")
                e(f"    %bw_{tag}, %bv_{tag} = channel.reserve {ch_pref}_{col} : channel<{tb}> -> (write<{tb}>, view<{b_i32}xi32>)")
                e(f"    %bt_{tag} = kernel.async.copy %bext_{tag} to %bv_{tag} {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{b_i32}xi32> to view<{b_i32}xi32> -> kernel.async.token")
                toks.append(f"%bt_{tag}"); wrs.append(f"%bw_{tag}")
        tok_types = ", ".join(["kernel.async.token"] * len(toks))
        e(f"    %bgp_{ri} = kernel.async.group {', '.join(toks)} : {tok_types} -> kernel.async.group")
        e(f"    kernel.async.wait %bgp_{ri} {{newer_groups = 0}} : kernel.async.group")
        for w in wrs:
            e(f"    channel.publish {w} : write<{tb}>")
    e("  }")

    c_mhalf_off = M_BLK * half_strips * 512  # 8,192 B
    for col in range(8):
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            peer_tid = col * 4 + (r ^ 1)
            ev_tid = col * 4 + (r & ~1)
            od_tid = col * 4 + (r | 1)
            is_ev = (r & 1) == 0
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e("    %c0 = index.constant 0 : index")
            e("    %c1 = index.constant 1 : index")
            e("    %c2 = index.constant 2 : index")
            e(f"    %nmo = index.constant {n_mo} : index")
            e(f"    %nk = index.constant {n_k} : index")
            e(f"    %ng = index.constant {n_grp} : index")
            e(f"    %i_apkt = scalar.constant {A_PKT_BYTES} : i32")
            e(f"    %i_bpkt = scalar.constant {B_REC_BYTES} : i32")
            e(f"    %i_st_raw = scalar.constant {STRIP_RAW_BYTES} : i32")
            e("    %i_zero = scalar.constant 0 : i32")
            e("    %i_512 = scalar.constant 512 : i32")
            e("    %i_1024 = scalar.constant 1024 : i32")
            e(f"    %i_cmh = scalar.constant {c_mhalf_off} : i32")

            e("    scf.for %mo = [%c0 to %nmo step %c1] {")
            if is_ev:
                e(f"      %cw0, %cv0 = channel.reserve %cch_{tid} : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
            e("      %a_base = index.mul %mo, %nk : index")
            e("      scf.for %ki = [%c0 to %nk step %c1] {")
            e("        %is_k0 = index.cmp eq, %ki, %c0 : index")
            e(f"        %ar, %av = channel.acquire %ach_{tid} : channel<{ta}> -> (read<{ta}>, view<{a_i32}xi32>)")
            e("        %a_tot = index.add %a_base, %ki : index")
            e("        %a_sl = index.rem %a_tot, %c2 : index")
            e("        %a_sl_i = index.cast %a_sl : index to i32")
            e("        %a_off = scalar.muli %a_sl_i, %i_apkt : i32")
            e(f"        %ws, %wsv = channel.reserve %srch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
            e("        channel.publish %ws : write<tile<1xi32>>")
            e(f"        %rs, %rsv = channel.acquire %srch_{peer_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
            e("        %b_kbase = index.mul %a_tot, %ng : index")
            e("        scf.for %gi = [%c0 to %ng step %c1] {")
            e(f"          %br, %bv = channel.acquire %bch_{tid} : channel<{tb}> -> (read<{tb}>, view<{b_i32}xi32>)")
            e("          %b_tot = index.add %b_kbase, %gi : index")
            e("          %b_sl = index.rem %b_tot, %c2 : index")
            e("          %b_sl_i = index.cast %b_sl : index to i32")
            e("          %b_off0 = scalar.muli %b_sl_i, %i_bpkt : i32")
            e("          %b_off1 = scalar.addi %b_off0, %i_st_raw : i32")
            e("          %gi_i = index.cast %gi : index to i32")
            e("          %cm0_s0 = scalar.muli %gi_i, %i_1024 : i32")
            e("          %cm1_s0 = scalar.addi %cm0_s0, %i_cmh : i32")
            e("          %cm0_s1 = scalar.addi %cm0_s0, %i_512 : i32")
            e("          %cm1_s1 = scalar.addi %cm1_s0, %i_512 : i32")
            for si, boff, c0, c1 in [(0, "%b_off0", "%cm0_s0", "%cm1_s0"), (1, "%b_off1", "%cm0_s1", "%cm1_s1")]:
                if not skip_unpack_for_ablation:
                    e(f"          low.invoke @unpack_mxfp4_strip_k256(%bl_{tid}, {boff}, %bu_{tid}) : (buffer, i32, buffer)")
                e("          scf.if %is_k0 {")
                if is_ev:
                    e(f"            low.invoke @v3_uk_mmul(%al_{ev_tid}, %a_off, %bu_{tid}, %cl_{tid}, {c0}) : (buffer, i32, buffer, buffer, i32)")
                    e(f"            low.invoke @v3_uk_mmul(%al_{od_tid}, %a_off, %bu_{tid}, %cl_{tid}, {c1}) : (buffer, i32, buffer, buffer, i32)")
                else:
                    e(f"            low.invoke @v3_uk_mmul(%al_{od_tid}, %a_off, %bu_{tid}, %cl_{tid}, {c1}) : (buffer, i32, buffer, buffer, i32)")
                    e(f"            low.invoke @v3_uk_mmul(%al_{ev_tid}, %a_off, %bu_{tid}, %cl_{tid}, {c0}) : (buffer, i32, buffer, buffer, i32)")
                e("          } else {")
                if is_ev:
                    e(f"            low.invoke @v3_uk_acc(%al_{ev_tid}, %a_off, %bu_{tid}, %cl_{tid}, {c0}) : (buffer, i32, buffer, buffer, i32)")
                    e(f"            low.invoke @v3_uk_acc(%al_{od_tid}, %a_off, %bu_{tid}, %cl_{tid}, {c1}) : (buffer, i32, buffer, buffer, i32)")
                else:
                    e(f"            low.invoke @v3_uk_acc(%al_{od_tid}, %a_off, %bu_{tid}, %cl_{tid}, {c1}) : (buffer, i32, buffer, buffer, i32)")
                    e(f"            low.invoke @v3_uk_acc(%al_{ev_tid}, %a_off, %bu_{tid}, %cl_{tid}, {c0}) : (buffer, i32, buffer, buffer, i32)")
                e("          }")
            e(f"          channel.release %br : read<{tb}>")
            e("        }")
            e("        channel.release %rs : read<tile<1xi32>>")
            e(f"        %wd, %wdv = channel.reserve %sdch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
            e("        channel.publish %wd : write<tile<1xi32>>")
            e(f"        %rd, %rdv = channel.acquire %sdch_{peer_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
            e("        channel.release %rd : read<tile<1xi32>>")
            e(f"        channel.release %ar : read<{ta}>")
            e("      }")
            if is_ev:
                e(f"      channel.publish %cw0 : write<{tc}>")
                e(f"      %cw1, %cv1 = channel.reserve %cch_{tid} : channel<{tc}> -> (write<{tc}>, view<{c_i32}xi32>)")
                e(f"      %rco, %rcov = channel.acquire %srch_{peer_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e(f"      low.invoke @v3_copy_c(%cl_{peer_tid}, %cl_{tid}, %i_zero) : (buffer, buffer, i32)")
                e("      channel.release %rco : read<tile<1xi32>>")
                e(f"      %wdc, %wdcv = channel.reserve %sdch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("      channel.publish %wdc : write<tile<1xi32>>")
                e(f"      channel.publish %cw1 : write<{tc}>")
            else:
                e(f"      %wsc, %wscv = channel.reserve %srch_{tid} : channel<tile<1xi32>> -> (write<tile<1xi32>>, view<1xi32>)")
                e("      channel.publish %wsc : write<tile<1xi32>>")
                e(f"      %rdc, %rdcv = channel.acquire %sdch_{peer_tid} : channel<tile<1xi32>> -> (read<tile<1xi32>>, view<1xi32>)")
                e("      channel.release %rdc : read<tile<1xi32>>")
            e("    }")
            e("  }")

    e("}")
    e("")
    return "\n".join(L)
