#!/usr/bin/env python3
"""4-Row Hardware Accumulator Cascade Dense GEMM (AIE2P XDNA2, HRX array_program + locked schedule).

Architecture:
  - 8 columns x 4 rows = 32 AIE2P compute tiles, 4-row vertical accumulator cascade per column:
      Row 5 (head) -> Row 4 (mid) -> Row 3 (mid) -> Row 2 (tail)
    over the 512-bit/cycle hardware cascade bus (`vmov.mcd.acc` + `maddmac.bfp.ex-ex.scd`).
  - Rows 5, 4, 3 hold ZERO C buffer in Core SRAM and perform ZERO C load/store VLIW ops!
  - Row 2 (tail) accumulates in FP32 and stores BF16 C directly (`512 B` per 16x16 sub-tile),
    cutting Tail C SRAM in HALF vs FP32 C and eliminating the last-pass convert loop!
  - Unlocks wide MP=6..8 (cutting MemTile->Core W replay to 4.5-6.0 B/MMA < 7.7 B/cyc!)
    and NP=5..6 (N=640..768, cutting A broadcast to 6.0-7.2 B/MMA < 7.7 B/cyc!).
  - Compiles with HRX loom-compile (`0` spills, `0` hazards) with continuation support
    (`LOOM_EXP_PANEL_GROUPS=<passes>`, `LOOM_EXP_ROUTE_RESET=1`, `LOOM_EXP_LOCKED_PACK=1`,
    `LOOM_EXP_LATE_STORAGE=1`).
"""
from __future__ import annotations

import argparse
import os
import pathlib
import re
import subprocess
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gen_npu_prefill_bridge as gb

HRX_LOOM_COMPILE = "/home/q/Development/Scratch/patch-audit/hrx-v/build/cmake/loom/src/loom/tools/loom-compile/loom-compile"
AIE2P_TARGET = "amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11"

MBMS4 = "(reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x4>"
MBMS2_4 = "(reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>"
ORDER_C = (0, 2, 1, 3)  # (a_half = c >> 1, w_half = c & 1)
LAGU = 9
WB = 9


def slab_bytes(ks: int) -> int:
    return (144 * ks + 63) // 64 * 64


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def stream_bytes(cols: int, nb: int, mp: int, np_col: int, ks: tuple[int, int, int, int], passes: int) -> tuple[int, int, int]:
    a = sum(nb * passes * mp * slab_bytes(k) for k in ks)
    w = cols * sum(passes * np_col * slab_bytes(k) for k in ks)
    c = cols * nb * mp * np_col * 512
    return int(a), int(w), int(c)


def pack_cascade_dense_a(
    A_mxk: np.ndarray,
    mp: int,
    ks: tuple[int, int, int, int],
    passes: int,
) -> np.ndarray:
    """Pack A [M, K] -> [4_slice][nb][passes][mp][slab_bytes(ks[r])] bfp16ebs8."""
    M, K = A_mxk.shape
    M_tile = 16 * mp
    k_pass = 8 * sum(ks)
    assert M % M_tile == 0 and K == passes * k_pass
    nb = M // M_tile
    # [nb, mp, 2_mh, 8_r, passes, sum(ks), 8_k]
    A_blk = A_mxk.astype(np.float32).reshape(nb, mp, 2, 8, passes, sum(ks), 8)
    parts = []
    k_off = 0
    for kr in ks:
        sb = slab_bytes(kr)
        # [nb, passes, mp, kr, 2_mh, 8_r, 8_k]
        sl = A_blk[:, :, :, :, :, k_off : k_off + kr, :].transpose(0, 4, 1, 5, 2, 3, 6)
        q = gb.quant_bfp16_ebs8_vec(sl).reshape(nb, passes, mp, kr * 144)
        if sb > kr * 144:
            pad = np.zeros((nb, passes, mp, sb), dtype=np.uint8)
            pad[..., : kr * 144] = q
            q = pad
        parts.append(np.ascontiguousarray(q).ravel())
        k_off += kr
    return np.concatenate(parts)


def pack_cascade_dense_w(
    W_nxk: np.ndarray,
    cols: int,
    np_col: int,
    ks: tuple[int, int, int, int],
    passes: int,
) -> np.ndarray:
    """Pack W [N, K] -> [cols][4_slice][passes][np_col][slab_bytes(ks[r])] bfp16ebs8."""
    N, K = W_nxk.shape
    k_pass = 8 * sum(ks)
    assert N == cols * 16 * np_col and K == passes * k_pass
    # [cols, np_col, 2_nh, 8_c, passes, sum(ks), 8_k]
    W_blk = W_nxk.astype(np.float32).reshape(cols, np_col, 2, 8, passes, sum(ks), 8)
    col_parts = []
    for c in range(cols):
        k_off = 0
        for kr in ks:
            sb = slab_bytes(kr)
            # [passes, np_col, kr, 2_nh, 8_c, 8_k]
            sl = W_blk[c, :, :, :, :, k_off : k_off + kr, :].transpose(3, 0, 4, 1, 2, 5)
            q = gb.quant_bfp16_ebs8_vec(sl).reshape(passes, np_col, kr * 144)
            if sb > kr * 144:
                pad = np.zeros((passes, np_col, sb), dtype=np.uint8)
                pad[..., : kr * 144] = q
                q = pad
            col_parts.append(np.ascontiguousarray(q).ravel())
            k_off += kr
    return np.concatenate(col_parts)


def unpack_cascade_dense_c(
    c_raw_u16: np.ndarray, cols: int, nb: int, mp: int, np_col: int, flipped: bool = False
) -> np.ndarray:
    """Unpack BF16 C -> [16*mp*nb, 16*np_col*cols] f32."""
    if flipped:
        # [cols, nb, np_col, mp, 2_nh, 2_mh, 8_c, 8_r] -> [nb, mp, 2_mh, 8_r, cols, np_col, 2_nh, 8_c]
        arr = c_raw_u16.reshape(cols, nb, np_col, mp, 2, 2, 8, 8)
        f32 = bf16_u16_to_f32(arr)
        return np.ascontiguousarray(f32.transpose(1, 3, 5, 7, 0, 2, 4, 6).reshape(16 * mp * nb, 16 * np_col * cols))
    arr = c_raw_u16.reshape(cols, nb, mp, np_col, 2, 2, 8, 8)
    f32 = bf16_u16_to_f32(arr)
    return np.ascontiguousarray(f32.transpose(1, 2, 4, 6, 0, 3, 5, 7).reshape(16 * mp * nb, 16 * np_col * cols))


def _astage(r: int, cols: int) -> int:
    return 2 * r if 2 * r < cols else (2 * r + 1) % cols


def _emit_array_program(
    L: list[str],
    cols: int,
    nb: int,
    mp: int,
    np_col: int,
    ks: tuple[int, int, int, int],
    passes: int,
    entry: str,
) -> None:
    e = L.append
    roles = ("head", "mid", "mid", "tail")
    e("aie2p.target<array> @array_target\naie2p.target<core> @core_target\n")
    e(f"low.func.def public retain target<amd.xdna.aie2p.array>(@array_target) abi(array_program) @{entry}() asm {{")
    for k, v in (("zero", 0), ("one", 1), ("two", 2), ("nw", 4 * cols), ("rec", nb * passes)):
        e(f"  %{k} = constant.u32 {v} : reg<aie2p.array.scalar : index>")
    e("  %origin = constant.u64 0 : reg<aie2p.array.offset : offset>")
    e("  %workers = group %nw")
    e('  %ab = binding 0, "read"')
    e('  %wb = binding 1, "read"')
    e('  %cb = binding 2, "write"')
    for i in range(max(cols, 2, mp) + 6):
        e(f"  %n{i} = constant.u32 {i} : reg<aie2p.array.scalar : index>")
    panel = sum(passes * np_col * slab_bytes(k) for k in ks)

    for c in range(cols):
        for r, role in enumerate(roles):
            e(f"  %lane{c}_{r} = constant.u32 {c * 4 + r} : reg<aie2p.array.scalar : index>")
            e(f"  %k{c}_{r} = worker %workers, %lane{c}_{r}, @{role}")
            e(f"  constrain.location %k{c}_{r}, %n{c}, %n{5 - r}")

    # C first (BF16: 512 B per 16x16 sub-tile -> 128 * np_col i32 words per M-slab segment!)
    e(f"  %ncols = constant.u32 {cols} : reg<aie2p.array.scalar : index>")
    e(f"  %nseg = constant.u32 {nb * mp} : reg<aie2p.array.scalar : index>")
    c_words = 128 * np_col
    e(f"  %c_all = receiver %cb, 0 : reg<aie2p.array.receiver : tile<{cols}x{nb * mp}x{c_words}xi32>>")
    for c in range(cols):
        e(f"  %cr{c} = partition.receiver %c_all, %origin, %n{c}, %ncols : reg<aie2p.array.receiver : tile<{c_words}xi32>>")
        e(f"  %sc{c} = sender %k{c}_3, 2 : reg<aie2p.array.sender : tile<{c_words}xi32>>")
        e(f"  %chc{c} = channel %sc{c}, %cr{c}, %n{mp}, %nseg : reg<aie2p.array.channel : tile<{c_words}xi32>>")
        e(f"  constrain.leaf_sync %chc{c}")

    # Weights: per-column panels staged in column's MemTile, replayed nb times
    for c in range(cols):
        for r in range(4):
            wrec = np_col * slab_bytes(ks[r])
            w_off = c * panel + sum(passes * np_col * slab_bytes(ks[j]) for j in range(r))
            e(f"  %wo{c}_{r} = constant.u64 {w_off} : reg<aie2p.array.offset : offset>")
            e(f"  %ws{c}_{r} = sender %wb, 0 : reg<aie2p.array.sender : tile<{nb}x{passes}x{wrec // 4}xi32, "
              f"#encoding.layout.strided<strides=[0, {wrec // 4}, 1]>>>")
            e(f"  %wv{c}_{r} = view.sender %ws{c}_{r}, %wo{c}_{r} : reg<aie2p.array.sender : tile<{wrec // 4}xi32>>")
            e(f"  %rw{c}_{r} = receiver %k{c}_{r}, 1 : reg<aie2p.array.receiver : tile<{wrec // 4}xi32>>")
            e(f"  %chw{c}_{r} = channel %wv{c}_{r}, %rw{c}_{r}, %two, %rec : reg<aie2p.array.channel : tile<{wrec // 4}xi32>>")
            e(f"  constrain.stage %chw{c}_{r}, %n{c if cols > 1 else 1}")

    # Activations: 1 stream per row, 1 slab per record, staged in MemTile and multicast along row
    for r in range(4):
        fa = slab_bytes(ks[r])
        a_off = sum(nb * passes * mp * slab_bytes(k) for k in ks[:r])
        arec = f"{fa // 4}xi32"
        e(f"  %ao{r} = constant.u64 {a_off} : reg<aie2p.array.offset : offset>")
        e(f"  %as{r} = sender %ab, 0 : reg<aie2p.array.sender : tile<{nb * passes * mp}x{fa // 4}xi32>>")
        e(f"  %a{r} = view.sender %as{r}, %ao{r} : reg<aie2p.array.sender : tile<{arec}>>")
        e(f"  %arec{r} = constant.u32 {nb * passes * mp} : reg<aie2p.array.scalar : index>")
        for j in range(cols):
            c = (2 * r + j) % cols
            e(f"  %ra{c}_{r} = receiver %k{c}_{r}, 0 : reg<aie2p.array.receiver : tile<{arec}>>")
            e(f"  %cha{c}_{r} = channel %a{r}, %ra{c}_{r}, %two, %arec{r} : reg<aie2p.array.channel : tile<{arec}>>")
            e(f"  constrain.leaf_sync %cha{c}_{r}")
            e(f"  constrain.stage %cha{c}_{r}, %n{_astage(r, cols) if cols > 1 else 2}")

    e("  return\n}\n")


def _emit_leaf(
    L: list[str],
    role: str,
    ks: int,
    mp: int,
    np_col: int,
    passes: int,
    mu: int = 2,
) -> None:
    """Emit schedule(locked) AIE2P core leaf for head / mid / tail (BF16 C on tail)."""
    e = L.append
    tail = (role == "tail")
    mid = (role == "mid")
    fa = slab_bytes(ks)
    acap = 2
    assert mp % mu == 0 and (mu % acap == 0 or (mu, acap) == (1, 2))

    e(f"low.func.def schedule(locked) target<amd.xdna.aie2p.core>(@core_target) abi(object_function) @{role}() asm {{")
    e("  %a = resource<native_pointer> {index = 0, source_type = buffer} : reg<aie2p.ep>")
    e("  %w = resource<native_pointer> {index = 1, source_type = buffer} : reg<aie2p.ep>")
    if tail:
        e("  %o = resource<native_pointer> {index = 2, source_type = buffer} : reg<aie2p.ep>")
    if role != "head":
        e("  set.scd-enable 1")
    if role != "tail":
        e("  set.mcd-enable 1")
    else:
        e("  set.rounding 12")

    e("  %cfs = storage {byte_alignment = 64, byte_length = 64} : low.storage<private>")
    e("  %cfp = storage_address %cfs : low.storage<private> -> reg<aie2p.ep>")
    e("  %conf0 = mova.i32 780")
    e("  st %conf0, %cfp, 0")
    e("  %am1 = mova.i32 -1")
    if role != "head":
        e("  %qsel0 = mova.i32 0")
    e("  %one = mova.i32 1")
    e("  %zero = mova.i32 0")
    e(f"  %nmp = mova.i32 {mp // mu}")
    e("  %conf = lda %cfp, 0")
    e("  %k16 = mova.i32 16")
    e(f"  %kks = mova.i32 {fa // 16}")
    e("  %fstep = mul %k16, %kks")
    e("  %mf = mov.modifier %fstep")
    e("  %cstep = mova.i32 512")
    e("  %mcs = mov.modifier %cstep")
    e("  %mz = mov.modifier %zero")

    if tail:
        e("  %cst = storage {byte_alignment = 64, byte_length = 64} : low.storage<private>")
        e("  %cnp = storage_address %cst : low.storage<private> -> reg<aie2p.ep>")
        e(f"  %npass = mova.i32 {passes}")
        e("  %cnt = lda %cnp, 0")
        e("  %first = lt %cnt, %one")
        e(f"  %pm2 = mova.i32 {passes - 2}")
        e("  %clast = lt %pm2, %cnt")
        # 512-byte zero buffer for first pass BF16 C load
        e("  %zst = storage {byte_alignment = 64, byte_length = 512} : low.storage<private>")
        e("  %zbp = storage_address %zst : low.storage<private> -> reg<aie2p.ep>")
        e("  low.cond_br %first, ^zfill, ^nofill : reg<aie2p.er>")
        e("^nofill:")
        e("  %olc = copy %o : reg<aie2p.ep> -> reg<aie2p.ep>")
        e("  %olb = padda %olc, 256")
        e("  low.br ^start(%olb: reg<aie2p.ep>)")
        e("^zfill:")
        e("  %zacc = acc.clear.f32x64")
        e("  %zp = slice %zacc[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
        e("  %zbc = copy %zbp : reg<aie2p.ep> -> reg<aie2p.ep>")
        e("  %zbb = padda %zbc, 256")
        for q in range(16):
            e(f"  vst.convert.f32x16.to.bf16x16 %zp, %zbb, {32 * q - 256}")
        e("  low.br ^start(%zbb: reg<aie2p.ep>)")
        e("^start(%plb: reg<aie2p.ep>):")
        e("  %cn1 = add.rr %cnt, %one")
        e("  %cwrap = lt %cn1, %npass")
        e("  %cnn = mul %cn1, %cwrap")
        e("  st %cnn, %cnp, 0")

    # Body
    NT = np_col * mu
    e("  %lo_a = vlda.load-fifo.low512 %a, 0")
    e("  %lo_w = vlda.load-fifo.low512 %w, 0")
    e("  %fa0 = vlda.load-fifo.high512 %a, %lo_a, 64")
    e("  %fw0 = vlda.load-fifo.high512 %w, %lo_w, 64")
    if tail:
        e("  %oc = copy %o : reg<aie2p.ep> -> reg<aie2p.ep>")
        e("  %ob = padda %oc, 256")
        po0, pct = "%ob", "reg<aie2p.ep>"
        e("  %nf = lt %zero, %cnt")
        e("  %lstep = mul %cstep, %nf")
        e("  %mls = mov.modifier %lstep")
        pla, plp = ", %plb: reg<aie2p.ep>", ", %pl: reg<aie2p.ep>"
    else:
        po0, pct = "%zero", "reg<aie2p.er>"
        pla = plp = ""

    hdr = len(L)
    e(f"  low.br ^outer(%zero: reg<aie2p.er>, %a: reg<aie2p.ep>, {po0}: {pct}, %fa0: reg<aie2p.eldfiforeg>, %fw0: reg<aie2p.eldfiforeg>{pla})")
    e(f"^outer(%mp: reg<aie2p.er>, %pa: reg<aie2p.ep>, %po: {pct}, %fa: reg<aie2p.eldfiforeg>, %fw: reg<aie2p.eldfiforeg>{plp}):")
    e("  %omore = lt %mp, %nmp")
    e("  low.cond_br %omore, ^obody, ^exit : reg<aie2p.er>")
    e("^obody:")

    pc = ["%po"] + [f"%pc{t}" for t in range(1, NT)]
    pl = (["%pl"] + [f"%pl{t}" for t in range(1, NT)]) if tail else pc
    fifo = {"a": "%fa", "w": "%fw"}

    def units_for(t: int):
        x = f"s{t}"
        tw, tm = t % np_col, t // np_col
        if tw == 0:
            wp, wsrc = [], "%w"
        else:
            wp = [f"  %{x}w0 = copy %w : reg<aie2p.ep> -> reg<aie2p.ep>"]
            for j in range(tw):
                wp.append(f"  %{x}w{j + 1} = padds.modifier %{x}w{j}, %mf")
            wsrc = f"%{x}w{tw}"
        asrc, ap = "%pa", []
        sm = tm % acap
        if sm:
            ap = [f"  %{x}am0 = copy %pa : reg<aie2p.ep> -> reg<aie2p.ep>"]
            for j in range(sm):
                ap.append(f"  %{x}am{j + 1} = padds.modifier %{x}am{j}, %mf")
            asrc = f"%{x}am{sm}"
        if tw == 0:
            ap = (["  rel %one, 0"] if t > 0 else []) + ["  acq %am1, 0"] + ap
        positions = [f"  %{x}qa = mova.fifo.position 0", f"  %{x}qw = mova.fifo.position 0"]
        early = (wp + positions) if not tail and t > 0 else []
        init = (
            ap
            + [f"  %{x}pa = copy {asrc} : reg<aie2p.ep> -> reg<aie2p.eps>"]
            + ([] if early else wp)
            + [f"  %{x}pw = copy {wsrc} : reg<aie2p.ep> -> reg<aie2p.eps>"]
            + ([] if early else positions)
            + [
                f"  %{x}pa1, %{x}fa1, %{x}qa1 = vlda.fill.512 %{x}pa, {fifo['a']}, %{x}qa",
                f"  %{x}pw1, %{x}fw1, %{x}qw1 = vldb.fill.512 %{x}pw, {fifo['w']}, %{x}qw",
            ]
        )
        st = {"pa": f"%{x}pa1", "fa": f"%{x}fa1", "qa": f"%{x}qa1", "pw": f"%{x}pw1", "fw": f"%{x}fw1", "qw": f"%{x}qw1"}
        units, carry, n = [], [], 0
        for k in range(ks):
            for i, (ln, h) in enumerate([("a", 0), ("w", 0), ("a", 1), ("w", 1)]):
                kk, nm = ("a", "a") if ln == "a" else ("b", "w")
                line = (
                    f"  %{x}{nm}{k}_{h}, %{x}p{ln}{k}_{h}, %{x}f{ln}{k}_{h}, %{x}q{ln}{k}_{h} = "
                    f"vld{kk}.pop.bfp16ebs8 {st['p' + ln]}, {st['f' + ln]}, {st['q' + ln]}"
                )
                st["p" + ln], st["f" + ln], st["q" + ln] = f"%{x}p{ln}{k}_{h}", f"%{x}f{ln}{k}_{h}", f"%{x}q{ln}{k}_{h}"
                units.append(carry + [line])
                carry = []
                if i % 2 == 0:
                    continue
                n += 1
                if n % 8 == 0 and n < 2 * ks:
                    fills = []
                    for ln2, kk2 in (("a", "a"), ("w", "b")):
                        fills.append(
                            f"  %{x}rp{ln2}{n}, %{x}rf{ln2}{n}, %{x}rq{ln2}{n} = "
                            f"vld{kk2}.fill.512 {st['p' + ln2]}, {st['f' + ln2]}, {st['q' + ln2]}"
                        )
                        st["p" + ln2], st["f" + ln2], st["q" + ln2] = f"%{x}rp{ln2}{n}", f"%{x}rf{ln2}{n}", f"%{x}rq{ln2}{n}"
                    units[-1].append(fills[0])
                    carry = [fills[1]]
        if carry:
            units.append(carry)
        fifo["a"], fifo["w"] = st["fa"], st["fw"]
        return early, init, units

    slots: dict[int, list[str]] = {}
    prologue: list[str] = []
    wblock: dict[int, list[list[str]]] = {}
    wb = 0 if tail else WB
    seam = bool(wb)
    seam0: list[str] = []

    for t in range(NT):
        base = t * ks * 4 - LAGU
        early, init, units = units_for(t)
        if wb and t > 0:
            s0 = t * ks * 4
            for i, line in enumerate(early):
                slots.setdefault(base - len(early) + i, []).append(line)
            wblock[t - 1] = [init] + units[:wb]
            for u in range(wb, len(units)):
                slots.setdefault(s0 + u - wb, []).extend(units[u])
            continue
        if seam:
            seam0 = init + [ln for u in units[:wb] for ln in u]
            for u in range(wb, len(units)):
                slots.setdefault(u - wb, []).extend(units[u])
            continue
        units[0] = init + units[0]
        for i, line in enumerate(early):
            g = base - (len(early) - i)
            (prologue if g < 0 else slots.setdefault(g, [])).append(line)
        for u, ulines in enumerate(units):
            g = base + u
            (prologue if g < 0 else slots.setdefault(g, [])).extend(ulines)

    def a_next(emit_fn):
        if (mu, acap) == (1, 2):
            emit_fn("  %ph = lshl %mp, %am1")
            emit_fn("  %ph2 = add.rr %ph, %ph")
            emit_fn("  %par = sub %mp, %ph2")
            emit_fn("  %fst2 = add.rr %fstep, %fstep")
            emit_fn("  %pst0 = mul %par, %fst2")
            if seam:
                emit_fn("  %pstr = sub %fstep, %pst0")
                emit_fn("  %pst = mul %pstr, %nxm")
            else:
                emit_fn("  %pst = sub %fstep, %pst0")
            emit_fn("  %pac = copy %pa : reg<aie2p.ep> -> reg<aie2p.ep>")
            emit_fn("  %pmod = mov.modifier %pst")
            emit_fn("  %pan = padds.modifier %pac, %pmod")
        else:
            emit_fn("  %pac = copy %pa : reg<aie2p.ep> -> reg<aie2p.ep>")
            emit_fn("  %pan = padds.modifier %pac, %mz")

    if seam:
        defd: list[str] = []
        used: set[str] = set()
        for ln in seam0:
            lhs, _, rhs = ln.partition("=")
            if rhs:
                defd += re.findall(r"%\w+", lhs)
            used |= set(re.findall(r"%\w+", rhs if rhs else lhs))
        kind = lambda n: (
            "mexa" if re.match(r"%s0[aw]\d", n) else
            "eps" if n.startswith("%s0p") else
            "eldfiforeg" if n.startswith("%s0f") else
            "erf2" if n.startswith("%s0q") else None
        )
        carried = [n for n in defd if kind(n) == "mexa" or (kind(n) and n not in used)]

        def seam_copy(pfx, pa_, fa_, fw_):
            out = []
            for ln in seam0:
                ln = re.sub(r"%s0(\w*)", lambda m: f"%{pfx}" + m.group(1) if "%s0" + m.group(1) in defd else m.group(0), ln)
                ln = re.sub(r"%pa\b", pa_, ln)
                out.append(re.sub(r"%fw\b", fw_, re.sub(r"%fa\b", fa_, ln)))
            return out

        ren = lambda pfx: [f"%{pfx}" + n[3:] for n in carried]
        cty = lambda names: "".join(f", {n}: reg<aie2p.{kind('%s0' + n[3:])}>" for n in names)
        L[hdr : hdr + 4] = seam_copy("e0", "%a", "%fa0", "%fw0") + [
            f"  low.br ^outer(%zero: reg<aie2p.er>, %a: reg<aie2p.ep>, {po0}: {pct}, %one: reg<aie2p.er>{cty(ren('e0'))})",
            f"^outer(%mp: reg<aie2p.er>, %pa: reg<aie2p.ep>, %po: {pct}, %more: reg<aie2p.er>{cty(carried)}):",
            "  low.cond_br %more, ^obody, ^exit : reg<aie2p.er>",
        ]
        nxt0 = seam_copy("n0", "%pan", fifo["a"], fifo["w"])
        lat = [
            "  %mpn = add.rr %mp, %one",
            "  %nxm = lt %mpn, %nmp",
            "  %cqn = copy %nxm : reg<aie2p.er> -> reg<aie2p.mr26_lock>",
        ]
        a_next(lat.append)
        init_n = [ln for ln in nxt0[1:] if ".pop." not in ln]
        pos = [ln for ln in init_n if "fifo.position" in ln]
        G_tot = NT * ks * 4
        bs = [
            g for g in range(G_tot - 10, G_tot - ks * 4, -1)
            if any("vldb.pop" in ln for ln in slots.get(g, []))
            and not any("vlda." in ln for ln in slots[g])
        ][: len(lat)]
        for g, ln in zip(sorted(bs), lat):
            slots[g].append(ln)
        for g, ln in ((G_tot - 9, pos[0]), (G_tot - 8, pos[1]), (G_tot - 7, "  rel %one, 0"), (G_tot - 3, "  acq.cond %am1, %cqn, 0")):
            slots.setdefault(g, []).append(ln)
        wblock[NT - 1] = [[ln for ln in init_n if ln not in pos]] + [[ln] for ln in nxt0 if ".pop." in ln]

    def emit_writes(t: int):
        blk = wblock.get(t, [[]])
        for line in blk[0]:
            e(line)
        units = blk[1:]
        wire = [(c, q) for q in range(4) for c in ORDER_C]
        for i, (c, q) in enumerate(wire):
            e(f"  %o{t}_{c}_{q} = slice {cur[c]}[{q}] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
            e(f"  vmov.mcd.acc %o{t}_{c}_{q}")
            for line in (units[i] if i < len(units) else []):
                e(line)
        for unit in units[len(wire) :]:
            for line in unit:
                e(line)

    n_init = 6
    for line in prologue[:n_init]:
        e(line)
    rest = prologue[n_init:]
    cur = [""] * 4

    if tail:
        e("  %cqa0 = copy %first : reg<aie2p.er> -> reg<aie2p.mr26_lock>")
        e("  acq.cond %am1, %cqa0, 2")
        # Fused BF16->FP32 accumulator load (0 vec512 regs, 0 spills!)
        lds = [f"  %l0_{c}_{q} = vlda.convert.bf16x16.to.f32x16 {pl[0]}, {128 * c + 32 * q - 256}" for c in range(4) for q in range(4)]
        for i, line in enumerate(lds):
            e(line)
            if i < len(rest):
                e(rest[i])
        for line in rest[len(lds) :]:
            e(line)
        for c in range(4):
            e(f"  %z0_{c} = concat(%l0_{c}_0, %l0_{c}_1, %l0_{c}_2, %l0_{c}_3) : {MBMS4}")
            cur[c] = f"%z0_{c}"
    else:
        for line in rest:
            e(line)

    sel = ""
    for t in range(NT):
        for k in range(ks):
            fq = k if tail else (k - 1 if mid else -1)
            if fq == 0:
                e(f"  %q{t}_{k} = copy %qsel0 : reg<aie2p.er> -> reg<aie2p.mr31_scd>")
                sel = f"%q{t}_{k}"
            for ci, c in enumerate(ORDER_C):
                g = (t * ks + k) * 4 + ci
                a_op, w_op = f"%s{t}a{k}_{c >> 1}", f"%s{t}w{k}_{c & 1}"
                if 0 <= fq < 4:
                    if ci == 3 and fq < 3:
                        e(f"  %m{t}_{k}_{c}, %q{t}_{k}n = maddmac.bfp.ex-ex.scd.increment {cur[c]}, {sel}, {a_op}, {w_op}, %conf")
                        sel = f"%q{t}_{k}n"
                    else:
                        e(f"  %m{t}_{k}_{c} = maddmac.bfp.ex-ex.scd {cur[c]}, {sel}, {a_op}, {w_op}, %conf")
                elif not tail and k == 0:
                    e(f"  %m{t}_{k}_{c} = mmul.bfp16ebs8.m8n8k8 {a_op}, {w_op}, %conf")
                else:
                    e(f"  %m{t}_{k}_{c} = mma.bfp16ebs8.m8n8k8 {cur[c]}, {a_op}, {w_op}, %conf")
                cur[c] = f"%m{t}_{k}_{c}"
                for line in slots.get(g, []):
                    e(line)

        nxt = t + 1 < NT
        if not tail:
            emit_writes(t)
            continue

        row_end = (t + 1) % np_col == 0
        if row_end and nxt:
            e(f"  %cqa{t + 1} = copy %first : reg<aie2p.er> -> reg<aie2p.mr26_lock>")
            e(f"  acq.cond %am1, %cqa{t + 1}, 2")
        if nxt:
            e(f"  %plc{t + 1} = copy {pl[t]} : reg<aie2p.ep> -> reg<aie2p.ep>")
            e(f"  %pl{t + 1} = padds.modifier %plc{t + 1}, %mls")

        # Hardware-fused BF16 C store (ST slot) + next BF16 C load (LDA slot) in parallel: 0 vec512 regs, 0 spills!
        for c in range(4):
            for q in range(4):
                off = 128 * c + 32 * q - 256
                if nxt:
                    e(f"  %l{t + 1}_{c}_{q} = vlda.convert.bf16x16.to.f32x16 {pl[t + 1]}, {off}")
                e(f"  %o{t}_{c}_{q} = slice {cur[c]}[{q}] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>")
                e(f"  vst.convert.f32x16.to.bf16x16 %o{t}_{c}_{q}, {pc[t]}, {off}")

        if row_end:
            e(f"  %cqr{t} = copy %clast : reg<aie2p.er> -> reg<aie2p.mr26_lock>")
            e(f"  rel.cond %one, %cqr{t}, 2")

        if nxt:
            e(f"  %pcc{t + 1} = copy {pc[t]} : reg<aie2p.ep> -> reg<aie2p.ep>")
            e(f"  %pc{t + 1} = padds.modifier %pcc{t + 1}, %mcs")
            for c in range(4):
                e(f"  %z{t + 1}_{c} = concat(%l{t + 1}_{c}_0, %l{t + 1}_{c}_1, %l{t + 1}_{c}_2, %l{t + 1}_{c}_3) : {MBMS4}")
                cur[c] = f"%z{t + 1}_{c}"

    if not seam:
        e("  rel %one, 0")
        a_next(e)
    if tail:
        e(f"  %pcl = copy {pc[-1]} : reg<aie2p.ep> -> reg<aie2p.ep>")
        e("  %pon = padds.modifier %pcl, %mcs")
        e(f"  %plx = copy {pl[-1]} : reg<aie2p.ep> -> reg<aie2p.ep>")
        e("  %pln = padds.modifier %plx, %mls")
    else:
        e("  %pon = copy %po : reg<aie2p.er> -> reg<aie2p.er>")

    if seam:
        e(f"  low.br ^outer(%mpn: reg<aie2p.er>, %pan: reg<aie2p.ep>, %pon: {pct}, %nxm: reg<aie2p.er>{cty(ren('n0'))})")
    else:
        e("  %mpn = add.rr %mp, %one")
        pln = ", %pln: reg<aie2p.ep>" if tail else ""
        e(f"  low.br ^outer(%mpn: reg<aie2p.er>, %pan: reg<aie2p.ep>, %pon: {pct}, {fifo['a']}: reg<aie2p.eldfiforeg>, {fifo['w']}: reg<aie2p.eldfiforeg>{pln})")

    e("^exit:")
    e("  return\n}\n")


def _emit_flipped_array_program(
    L: list[str],
    cols: int,
    nb: int,
    mp: int,
    np_col: int,
    ks: tuple[int, int, int, int],
    passes: int,
    entry: str,
    a_cap_tail: int = 2,
    a_cap_other: int = 2,
) -> None:
    """Emit flipped A/W array_program: A holds mp slabs/rec (multicast), W streams 1 slab/rec (replayed)."""
    e = L.append
    roles = ("head", "mid", "mid", "tail")
    e("aie2p.target<array> @array_target\naie2p.target<core> @core_target\n")
    e(f"low.func.def public retain target<amd.xdna.aie2p.array>(@array_target) abi(array_program) @{entry}() asm {{")
    for k, v in (("zero", 0), ("one", 1), ("two", 2), ("nw", 4 * cols), ("rec", nb * passes)):
        e(f"  %{k} = constant.u32 {v} : reg<aie2p.array.scalar : index>")
    e("  %origin = constant.u64 0 : reg<aie2p.array.offset : offset>")
    e("  %workers = group %nw")
    e('  %ab = binding 0, "read"')
    e('  %wb = binding 1, "read"')
    e('  %cb = binding 2, "write"')
    for i in range(max(cols, 2, mp, np_col) + 6):
        e(f"  %n{i} = constant.u32 {i} : reg<aie2p.array.scalar : index>")
    panel = sum(passes * np_col * slab_bytes(k) for k in ks)

    for c in range(cols):
        for r, role in enumerate(roles):
            e(f"  %lane{c}_{r} = constant.u32 {c * 4 + r} : reg<aie2p.array.scalar : index>")
            e(f"  %k{c}_{r} = worker %workers, %lane{c}_{r}, @{role}")
            e(f"  constrain.location %k{c}_{r}, %n{c}, %n{5 - r}")

    e(f"  %ncols = constant.u32 {cols} : reg<aie2p.array.scalar : index>")
    e(f"  %nseg = constant.u32 {nb * np_col} : reg<aie2p.array.scalar : index>")
    c_words = 128 * mp
    e(f"  %c_all = receiver %cb, 0 : reg<aie2p.array.receiver : tile<{cols}x{nb * np_col}x{c_words}xi32>>")
    for c in range(cols):
        e(f"  %cr{c} = partition.receiver %c_all, %origin, %n{c}, %ncols : reg<aie2p.array.receiver : tile<{c_words}xi32>>")
        e(f"  %sc{c} = sender %k{c}_3, 2 : reg<aie2p.array.sender : tile<{c_words}xi32>>")
        e(f"  %chc{c} = channel %sc{c}, %cr{c}, %n{np_col}, %nseg : reg<aie2p.array.channel : tile<{c_words}xi32>>")
        e(f"  constrain.leaf_sync %chc{c}")

    for c in range(cols):
        for r in range(4):
            fa = slab_bytes(ks[r])
            w_off = c * panel + sum(passes * np_col * slab_bytes(ks[j]) for j in range(r))
            wrec = f"{fa // 4}xi32"
            e(f"  %wo{c}_{r} = constant.u64 {w_off} : reg<aie2p.array.offset : offset>")
            e(f"  %ws{c}_{r} = sender %wb, 0 : reg<aie2p.array.sender : tile<{nb}x{passes * np_col}x{fa // 4}xi32, "
              f"#encoding.layout.strided<strides=[0, {fa // 4}, 1]>>>")
            e(f"  %wv{c}_{r} = view.sender %ws{c}_{r}, %wo{c}_{r} : reg<aie2p.array.sender : tile<{wrec}>>")
            e(f"  %rw{c}_{r} = receiver %k{c}_{r}, 1 : reg<aie2p.array.receiver : tile<{wrec}>>")
            e(f"  %wrec{c}_{r} = constant.u32 {nb * passes * np_col} : reg<aie2p.array.scalar : index>")
            e(f"  %chw{c}_{r} = channel %wv{c}_{r}, %rw{c}_{r}, %two, %wrec{c}_{r} : reg<aie2p.array.channel : tile<{wrec}>>")
            e(f"  constrain.leaf_sync %chw{c}_{r}")
            e(f"  constrain.stage %chw{c}_{r}, %n{c if cols > 1 else 1}")

    for r in range(4):
        arec_b = mp * slab_bytes(ks[r])
        a_off = sum(nb * passes * mp * slab_bytes(k) for k in ks[:r])
        arec = f"{arec_b // 4}xi32"
        acap = a_cap_tail if r == 3 else a_cap_other
        e(f"  %ao{r} = constant.u64 {a_off} : reg<aie2p.array.offset : offset>")
        e(f"  %as{r} = sender %ab, 0 : reg<aie2p.array.sender : tile<{nb * passes}x{arec_b // 4}xi32>>")
        e(f"  %a{r} = view.sender %as{r}, %ao{r} : reg<aie2p.array.sender : tile<{arec}>>")
        for j in range(cols):
            c = (2 * r + j) % cols
            e(f"  %ra{c}_{r} = receiver %k{c}_{r}, 0 : reg<aie2p.array.receiver : tile<{arec}>>")
            e(f"  %cha{c}_{r} = channel %a{r}, %ra{c}_{r}, %n{acap}, %rec : reg<aie2p.array.channel : tile<{arec}>>")
            e(f"  constrain.stage %cha{c}_{r}, %n{_astage(r, cols) if cols > 1 else 2}")

    e("  return\n}\n")


def _emit_flipped_leaf(
    L: list[str],
    role: str,
    ks: int,
    mp: int,
    np_col: int,
    passes: int,
    nu: int = 2,
) -> None:
    """Emit flipped A/W locked-schedule leaf (W streamed on port 1, A held on port 0)."""
    L_tmp: list[str] = []
    _emit_leaf(L_tmp, role, ks, mp=np_col, np_col=mp, passes=passes, mu=nu)
    for ln in L_tmp:
        if "index = 0, source_type = buffer" in ln:
            ln = ln.replace("index = 0", "index = 1")
        elif "index = 1, source_type = buffer" in ln:
            ln = ln.replace("index = 1", "index = 0")
        elif "acq %am1, 0" in ln:
            ln = ln.replace("acq %am1, 0", "acq %am1, 1")
        elif "rel %one, 0" in ln:
            ln = ln.replace("rel %one, 0", "rel %one, 1")
        elif "acq.cond %am1, %cqn, 0" in ln:
            ln = ln.replace("acq.cond %am1, %cqn, 0", "acq.cond %am1, %cqn, 1")
        L.append(ln)


def generate_cascade_dense(
    cols: int,
    nb: int,
    mp: int,
    np_col: int,
    ks: tuple[int, int, int, int],
    passes: int,
    entry: str,
    mu: int = 2,
    flipped: bool = True,
) -> str:
    assert len(ks) == 4 and ks[1] == ks[2] and passes >= 2 and 1 <= cols <= 8
    L: list[str] = []
    if flipped:
        _emit_flipped_array_program(L, cols, nb, mp, np_col, ks, passes, entry)
        _emit_flipped_leaf(L, "head", ks[0], mp, np_col, passes, nu=mu)
        _emit_flipped_leaf(L, "mid", ks[1], mp, np_col, passes, nu=mu)
        _emit_flipped_leaf(L, "tail", ks[3], mp, np_col, passes, nu=mu)
    else:
        _emit_array_program(L, cols, nb, mp, np_col, ks, passes, entry)
        _emit_leaf(L, "head", ks[0], mp, np_col, passes, mu=mu)
        _emit_leaf(L, "mid", ks[1], mp, np_col, passes, mu=mu)
        _emit_leaf(L, "tail", ks[3], mp, np_col, passes, mu=mu)
    return "\n".join(L)


def compile_cascade_dense(
    loom_path: pathlib.Path,
    xdna_path: pathlib.Path,
    entry: str,
    passes: int,
) -> None:
    env = os.environ.copy()
    env.update(
        dict(
            LOOM_EXP_LOCKED_PACK="1",
            LOOM_EXP_LATE_STORAGE="1",
            LOOM_EXP_LS_SEND_PITCH="1",
            LOOM_EXP_PANEL_GROUPS=str(passes),
            LOOM_EXP_ROUTE_RESET="1",
        )
    )
    r = subprocess.run(
        [
            HRX_LOOM_COMPILE,
            str(loom_path),
            f"--root=@{entry}",
            f"--target={AIE2P_TARGET}",
            f"--output={xdna_path}",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"loom-compile failed for {entry}:\n{r.stderr[-2000:]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("runtime/build/npu_kernels"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    # 1. Production legacy-shape 4-row cascade dense (flipped A/W, N=1024, K=3072, MP=4, NP=8)
    for nb in (64, 256):
        M = 16 * 4 * nb
        name = f"nc16_4k_cascade_dense_m{M}_n1024_k3072"
        src = generate_cascade_dense(8, nb, 4, 8, (34, 34, 34, 26), 3, name, mu=2, flipped=True)
        lp = args.out_dir / f"{name}.loom"
        xp = args.out_dir / f"{name}.xdna"
        lp.write_text(src)
        compile_cascade_dense(lp, xp, name, 3)
        print(f"Compiled {xp} ({xp.stat().st_size} B)")

    # 2. Strike 5 unstalled unflipped 4-row cascade dense (MP=6, NP=5 -> N=640, W=6.00 B/MMA, A=7.20 B/MMA,
    #    ks=(34,34,34,26), passes=3 -> 98.7% VEC saturation, 1.232 cyc/MMA = 47.9 TF, 0 spills, 0 hazards,
    #    M=24576 cuts W refetch by 33% vs m16384 AND keeps 39 GB/s cold-NVMe immunity!)
    for nb in (64, 256):
        M = 16 * 6 * nb
        name = f"nc16_4k_cascade_dense_m{M}_n640_k3072"
        src = generate_cascade_dense(8, nb, 6, 5, (34, 34, 34, 26), 3, name, mu=2, flipped=False)
        lp = args.out_dir / f"{name}.loom"
        xp = args.out_dir / f"{name}.xdna"
        lp.write_text(src)
        compile_cascade_dense(lp, xp, name, 3)
        print(f"Compiled {xp} ({xp.stat().st_size} B)")

    # 3. Strike 5 exact-N=768 unflipped 4-row cascade dense (MP=8, NP=6 -> N=768, W=4.50 B/MMA, A=6.00 B/MMA,
    #    ks=(26,26,26,18), passes=4, M=32768 -> exact 4x768=3072 & #1085 slab-friendly!)
    for nb in (64, 256):
        M = 16 * 8 * nb
        name = f"nc16_4k_cascade_dense_m{M}_n768_k3072"
        src = generate_cascade_dense(8, nb, 8, 6, (26, 26, 26, 18), 4, name, mu=2, flipped=False)
        lp = args.out_dir / f"{name}.loom"
        xp = args.out_dir / f"{name}.xdna"
        lp.write_text(src)
        compile_cascade_dense(lp, xp, name, 4)
        print(f"Compiled {xp} ({xp.stat().st_size} B)")


if __name__ == "__main__":
    main()
