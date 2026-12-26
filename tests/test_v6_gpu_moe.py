#!/usr/bin/env python3
"""live gpu verification of the v6 HUF_PAIR + E8M0_SC8 + W2V6 MoE expert path.

drives the production C++ DispatchMoeExpertsW1/W2 v6 branches through the
`nc16_decode_v6_moe_probe` test hook on real experts from
`models/nemochonk-nano-95b-mxfp4-v6.nc16`:

  e8m0 scale decode (nc16_tans_e8m0_v5_decode, merged [ctx0|ctx1|w2|zero] LUT)
    -> sfc_mx4_huf_pair_w1   (w1 gemv + clamped_relu2, compacted alive rows)
    -> sfc_mx4_huf_pair_w2_zskip (w2 gemv over alive cols, transposed scales)
    -> nc16_tans_mxfp4_w2_combine (deterministic tree sum, router-weighted)

ground truth is the ORIGINAL checkpoint tensors (packer SafetensorsIndex),
dequantized with the same KVALUES_F32 / e8m0 helper as
tests/test_shannon_fast_gpu.py. the gpu accumulates with reassoc/contract fma,
so the criterion is max abs error <= 2e-4 (same bar as the dense test) plus a
relative-error report; it is a float tolerance, not an integer memcmp.

the probe runs ONE token through count experts (probe slot i == item id i,
eids[i] is the global expert id). it returns h_host (count*4096 f32 post-
activation w1 outputs, compacted physical slots) and out_host (768 f32
combined router-weighted w2 output).

modes:
  --dry-run   cpu-only: open the archive, pick experts, validate slabs/luts,
              print the full plan. no hal, no gpu, no hsaco load.
  default     real gpu parity run (requires exclusive gpu + built hsaicos)

usage:
  python3 tests/test_v6_gpu_moe.py --dry-run
  python3 tests/test_v6_gpu_moe.py [--n-experts N] [--seed S]
requires: runtime/build/libnc16_decode.so + runtime/build/kernels/*.hsaco
"""

from __future__ import annotations

import argparse
import ctypes
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "packer"))

from engine import runtime_bridge as rb  # noqa: E402
from engine import archive as A  # noqa: E402
from engine.archive import Nc16Archive  # noqa: E402
import pack_v6 as v6  # noqa: E402
import pack_nc16 as pnc  # noqa: E402

MODEL = Path("/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v6.nc16")
HSACO = REPO / "runtime" / "build" / "kernels"

TOL = 2e-4
NC16_PAGE = 4096
# mxfp4 nibble -> f32 value table (matches the kernel/packer contract)
KVALUES_F32 = np.array(
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float32
)

PASS: list[str] = []
FAIL: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)


def e8m0_to_f32_half_np(sc: np.ndarray) -> np.ndarray:
    e = sc.astype(np.uint32)
    bits = np.where(e < 2, np.uint32(2097152) << e, (e - np.uint32(1)) << np.uint32(23))
    return bits.view(np.float32)


def clamped_relu2_np(x: np.ndarray) -> np.ndarray:
    y = np.where(x > 0.0, 16.0 * np.tanh(x / 16.0), 0.0)
    return (y * y).astype(np.float32)


def al(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1)


def pick_experts(arc: Nc16Archive, n: int, layer: int = 0) -> list[int]:
    """Pick n expert_toc indices from ONE moe layer (real v6 slabs).

    A moe subset is one dispatch: every expert in it must share the layer's
    huf_pair + e8m0 tables (`DispatchMoeV6HufPairW1` rejects a mixed subset,
    matching the production path where hit/miss slots come from a single
    layer's router).
    """
    pick_list = [i for i, ed in enumerate(arc.expert_toc)
                 if int(ed.moe_idx) == layer]
    return pick_list[:n]


def validate_expert_slab(arc: Nc16Archive, i: int) -> dict:
    """Read + validate one real v6 expert slab. Returns staging info."""
    ed = arc.expert_toc[i]
    ml, e = int(ed.moe_idx), int(ed.expert_idx)
    tag = f"L{ml}E{e}"
    foff = int(ed.file_offset)
    slab_bytes = int(ed.slab_bytes)
    sh = A.Nc16ExpertSlabHdr.from_buffer_copy(arc.uring.read_bytes(foff, 640))
    ok = int(sh.magic) == A.NC16_SLAB_MAGIC and int(sh.flags) == 0xCB
    check(f"{tag} slab magic+flags 0xcb", ok,
          f"magic={int(sh.magic):#x} flags={int(sh.flags):#x}")
    na = int(sh.n_alive)
    w1_ext = al(int(sh.payload_bytes), NC16_PAGE)
    w2_off = foff + w1_ext
    w2h = A.Nc16V6W2Hdr.from_buffer_copy(arc.uring.read_bytes(w2_off, 64))
    check(f"{tag} W2V6 magic", int(w2h.magic) == A.NC16_V6_W2_MAGIC,
          f"{int(w2h.magic):#x}")
    check(f"{tag} w2 mode zskip (col_dir 4352)",
          int(w2h.col_dir_len) == 4352, f"col_dir_len={int(w2h.col_dir_len)}")
    return {
        "toc_idx": i, "moe_layer": ml, "expert": e, "tag": tag,
        "file_offset": foff, "slab_bytes": slab_bytes, "n_alive": na,
        "tbl_w1_nib": int(sh.tbl_w1_nib), "tbl_w2_nib": int(sh.tbl_w2_nib),
        "tbl_w1_scale": int(sh.tbl_w1_scale),
        "tbl_w1_scale_ctx1": int(sh.tbl_w1_scale_ctx1),
        "tbl_w2_scale": int(sh.tbl_w2_scale),
        "real_layer": int(arc.hdr.moe_layer_map[ml]),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-experts", type=int, default=3)
    ap.add_argument("--moe-layer", type=int, default=0,
                    help="moe layer to draw the expert subset from (one dispatch "
                         "must share the layer's huf_pair/e8m0 tables)")
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--model", default=str(MODEL))
    ap.add_argument("--dry-run", action="store_true",
                    help="cpu-only: validate + print plan, no gpu")
    args = ap.parse_args()

    if not Path(args.model).is_file():
        print(f"model not found: {args.model}")
        return 2

    t0 = time.time()
    arc = Nc16Archive(args.model, use_o_direct=False)
    check("archive version==6", arc.version == 6, f"v={arc.version}")
    print(f"opened v{arc.version} in {time.time() - t0:.1f}s", flush=True)

    picks = pick_experts(arc, args.n_experts, args.moe_layer)
    check(f"picked {args.n_experts} experts in one moe layer",
          len(picks) == args.n_experts, f"layer={args.moe_layer} items={picks}")
    if len(picks) < args.n_experts:
        arc.close()
        return 1

    infos = [validate_expert_slab(arc, i) for i in picks]
    # global expert id space: the probe indexes exp_desc by global eid.
    # use the per-layer expert count as n_experts (experts per moe layer).
    moe_layers = sorted(set(int(ed.moe_idx) for ed in arc.expert_toc))
    experts_per_layer = len(arc.expert_toc) // len(moe_layers)
    check("experts per moe layer derived", experts_per_layer > 0,
          f"{experts_per_layer} experts x {len(moe_layers)} layers")

    # slab pool geometry: slot_stride = max slab_bytes aligned to 4k
    slot_stride = al(max(info["slab_bytes"] for info in infos), NC16_PAGE)
    slab_pool_bytes = slot_stride * len(infos)
    print(f"slab pool: {len(infos)} slots x {slot_stride} B = "
          f"{slab_pool_bytes / 1024 ** 2:.1f} MiB", flush=True)

    # LUT staging plan: huf_pair tables (4096 B) + merged e8m0 triples (4096 B)
    triples = arc.v6_e8m0_triples()
    need_tids = set()
    for info in infos:
        need_tids.add(info["tbl_w1_nib"])
        need_tids.add(info["tbl_w2_nib"])
        need_tids.add(info["tbl_w1_scale"])
        need_tids.add(info["tbl_w1_scale_ctx1"])
        need_tids.add(info["tbl_w2_scale"])
    # merged e8m0: the triple slot holds [ctx0|ctx1|w2|zero]; lut_offs[ctx0]
    # binds [ctx0|ctx1] (2048 B), lut_offs[w2] binds [w2|zero] (2048 B).
    e8m0_slots = {}  # ctx0_tid -> slot base offset (assigned below)
    lut_plan = []    # (tid, nbytes, src_bytes) in staging order
    cur = 0
    staged_e8m0 = set()
    for info in infos:
        t0_, t1_, t2_ = (info["tbl_w1_scale"], info["tbl_w1_scale_ctx1"],
                         info["tbl_w2_scale"])
        if t0_ not in staged_e8m0:
            staged_e8m0.add(t0_)
            e8m0_slots[t0_] = cur
            lut_plan.append(("e8m0_triple", t0_, 4096))
            cur += 4096
    for tid in sorted(need_tids):
        codec = arc.table_codec.get(tid)
        if codec == A.NC16_V6_TBL_CODEC_E8M0_SC8:
            continue  # handled by the merged triple slot above
        nb = arc.table_lut_bytes.get(tid, 4096)
        lut_plan.append(("single", tid, al(nb, NC16_PAGE)))
        cur += al(nb, NC16_PAGE)
    dense_bytes = al(cur, NC16_PAGE)
    print(f"dense lut pool: {dense_bytes / 1024:.0f} KiB, "
          f"{len(lut_plan)} slots", flush=True)

    if args.dry_run:
        print("\n=== DRY-RUN plan (no gpu access) ===", flush=True)
        for info in infos:
            print(f"  expert {info['tag']}: toc={info['toc_idx']} "
                  f"real_layer={info['real_layer']} na={info['n_alive']} "
                  f"slab={info['slab_bytes']} B @ file_off={info['file_offset']}",
                  flush=True)
            print(f"    tbl_w1_nib={info['tbl_w1_nib']} tbl_w2_nib={info['tbl_w2_nib']} "
                  f"e8m0=({info['tbl_w1_scale']},{info['tbl_w1_scale_ctx1']},"
                  f"{info['tbl_w2_scale']})", flush=True)
        print(f"  slot_stride={slot_stride} slab_pool_bytes={slab_pool_bytes}", flush=True)
        print(f"  dense_bytes={dense_bytes} n_experts={experts_per_layer}", flush=True)
        print(f"  e8m0 merged slots: {e8m0_slots}", flush=True)
        print("  kernels: nc16_tans_e8m0_v5_decode (nc16_tans_v5.hsaco)", flush=True)
        print("           sfc_mx4_huf_pair_w1/w2_zskip/w2_rm + nc16_v6_transpose_w2_scales"
              " (nc16_sfc_mxfp4.hsaco)", flush=True)
        print("           nc16_tans_mxfp4_w2_combine (nc16_tans_mxfp4.hsaco)", flush=True)
        print("\nDRY-RUN OK: archive + slabs + lut plan validated, no gpu touched.", flush=True)
        arc.close()
        print(f"\n{len(PASS)} passed, {len(FAIL)} failed", flush=True)
        return 1 if FAIL else 0

    # ------------------------------------------------------------------
    # real gpu path below (exclusive gpu required)
    # ------------------------------------------------------------------
    for f in ("nc16_sfc_mxfp4.hsaco", "nc16_tans_v5.hsaco", "nc16_tans_mxfp4.hsaco"):
        if not (HSACO / f).is_file():
            print(f"missing hsaco {HSACO / f}: run scripts/compile_gate_v6_static.sh first")
            arc.close()
            return 2

    hal = rb.LoomGpuHal()

    # ---- stage slab pool: whole expert slabs contiguously at slot_stride ----
    slab_buf = hal.alloc_buffer(slab_pool_bytes, min_alignment=NC16_PAGE)
    for slot, info in enumerate(infos):
        raw = arc.uring.read_bytes(info["file_offset"], info["slab_bytes"])
        dst = slab_buf.u8(slot * slot_stride, info["slab_bytes"])
        dst[: len(raw)] = np.frombuffer(raw, dtype=np.uint8)
    print(f"staged {len(infos)} slabs into slab pool", flush=True)

    # ---- stage dense LUT buffer: huf_pair tables + merged e8m0 triples ----
    dense_buf = hal.alloc_buffer(dense_bytes, min_alignment=NC16_PAGE)
    dense_buf.u8()[:] = 0
    lut_offs = (ctypes.c_uint64 * 192)()  # NC16_DECODE_MAX_TABLES
    cur = 0
    for kind, tid, nb in lut_plan:
        if kind == "e8m0_triple":
            # find the triple and stage [ctx0|ctx1|w2|zero]
            trip = [t for t in triples if t[0] == tid][0]
            base = cur
            for j, t in enumerate(trip):
                payload = bytes(arc.luts[t][: arc.table_lut_bytes[t]])
                off = base + j * 1024
                dense_buf.u8(off, len(payload))[:] = np.frombuffer(payload, dtype=np.uint8)
                lut_offs[t] = off
            # zero tail already zeroed by dense_buf.u8()[:] = 0
            lut_offs[trip[0]] = base          # ctx0 -> [ctx0|ctx1] bind
            cur += 4096
        else:
            payload = bytes(arc.luts[tid][: arc.table_lut_bytes[tid]])
            dense_buf.u8(cur, len(payload))[:] = np.frombuffer(payload, dtype=np.uint8)
            lut_offs[tid] = cur
            cur += nb
    print(f"staged {len(lut_plan)} lut slots into dense pool", flush=True)

    # ---- load hsaicos + resolve kernels ----
    kern = rb.Nc16DecodeKernels()
    for tag, fname, pairs in (
        ("sfc_mxfp4", "nc16_sfc_mxfp4.hsaco", [
            ("sfc_mx4_huf_pair_w1", "sfc_mx4_huf_pair_w1"),
            ("sfc_mx4_huf_pair_w2_zskip", "sfc_mx4_huf_pair_w2_zskip"),
            ("sfc_mx4_huf_pair_w2_rm", "sfc_mx4_huf_pair_w2_rm"),
            ("nc16_v6_transpose_w2_scales", "nc16_v6_transpose_w2_scales"),
        ]),
        ("tans_v5", "nc16_tans_v5.hsaco", [
            ("nc16_tans_e8m0_v5_decode", "tans_e8m0_v5_decode"),
        ]),
        ("tans_mxfp4", "nc16_tans_mxfp4.hsaco", [
            ("nc16_tans_mxfp4_w2_combine", "tans_mxfp4_w2_combine"),
        ]),
    ):
        hal.load_hsaco(tag, HSACO / fname)
        for sym, field in pairs:
            ptr = hal.lookup_kernel(tag, sym)
            check(f"kernel {sym} resolved", bool(ptr))
            setattr(kern, field, ctypes.c_void_p(int(ptr)))

    # ---- build cpu reference from safetensors ground truth ----
    lib5 = pnc.load_codec()
    idx = pnc.SafetensorsIndex(pnc.DEFAULT_MODEL_DIR)
    rng = np.random.default_rng(args.seed)

    eids = np.array([info["expert"] for info in infos], dtype=np.int32)
    w1_refs, w2_refs = [], []
    for info in infos:
        pref = f"layers.{info['real_layer']}.experts.{info['expert']}"
        w1p = np.frombuffer(idx.read_bytes(f"{pref}.w1.weight"), dtype=np.uint8)
        w1s = np.frombuffer(idx.read_bytes(f"{pref}.w1.weight_scale"), dtype=np.uint8)
        w2p = np.frombuffer(idx.read_bytes(f"{pref}.w2.weight"), dtype=np.uint8)
        w2s = np.frombuffer(idx.read_bytes(f"{pref}.w2.weight_scale"),
                            dtype=np.uint8).reshape(768, 4096 // 32)
        alive_bm = np.zeros(64, dtype=np.uint64)
        na_c = ctypes.c_uint16(0)
        aidx = np.empty(4096, dtype=np.uint16)
        w1n = np.empty((4096, 768), dtype=np.uint8)
        w1sa = np.empty((4096, 24), dtype=np.uint8)
        w2n = np.empty((768, 4096), dtype=np.uint8)
        lib5.nc16_strip_and_canon_expert(
            w1p.ctypes.data, w1s.ctypes.data, w2p.ctypes.data,
            alive_bm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            ctypes.byref(na_c),
            aidx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            w1n.ctypes.data, w1sa.ctypes.data, w2n.ctypes.data,
        )
        na = int(na_c.value)
        check(f"{info['tag']} reference n_alive matches slab",
              na == info["n_alive"], f"ref={na} slab={info['n_alive']}")
        # nc16_strip_and_canon_expert writes COMPACTED payloads into the front
        # of each buffer (dead rows/cols stripped), so both references are the
        # contiguous flat prefix, never a strided slice. w1n is (4096, 768) so
        # w1n[:na] already is that prefix; w2n is (768, 4096) row-major, so
        # w2n[:, :na] would be a STRIDED VIEW of the first na original columns
        # (dead ones included) instead of the compacted na alive columns.
        w1n = np.ascontiguousarray(w1n[:na])
        w1sa = np.ascontiguousarray(w1sa[:na])
        w2n = np.ascontiguousarray(w2n.ravel()[:768 * na].reshape(768, na))
        aidx = np.ascontiguousarray(aidx[:na])
        w1f = np.zeros((4096, 768), dtype=np.float32)
        w1f[aidx] = (KVALUES_F32[w1n.reshape(na, 24, 32)]
                     * e8m0_to_f32_half_np(w1sa)[:, :, None]).reshape(na, 768)
        w2f = np.zeros((768, 4096), dtype=np.float32)
        w2f[:, aidx] = (KVALUES_F32[w2n]
                        * e8m0_to_f32_half_np(w2s[:, aidx >> 5]))
        w1_refs.append(w1f)
        w2_refs.append(w2f)
    idx.close()

    # ---- create probe ctx ----
    probe = rb.load_decode_lib()
    eids_arr = (ctypes.c_int32 * len(infos))(*eids.tolist())
    pctx = probe.nc16_decode_v6_moe_probe_ctx(
        ctypes.c_void_p(hal._handle),
        ctypes.c_void_p(slab_buf.handle),
        slab_pool_bytes,
        slot_stride,
        ctypes.c_void_p(dense_buf.handle),
        lut_offs,
        192,
        ctypes.byref(kern),
        eids_arr,
        len(infos),
        experts_per_layer,
    )
    check("moe probe ctx created", bool(pctx))
    if not pctx:
        print("probe ctx failed:", probe.nc16_decode_last_error().decode()[:200])
        arc.close()
        hal.close()
        return 1

    # ---- run one token through the production v6 moe path ----
    count = len(infos)
    lat = rng.standard_normal(768).astype(np.float32)
    top_w = rng.uniform(0.05, 0.25, size=count).astype(np.float32)
    h_host = np.zeros(count * 4096, dtype=np.float32)
    out_host = np.zeros(768, dtype=np.float32)

    t = time.time()
    rc = probe.nc16_decode_v6_moe_probe(
        pctx, count,
        top_w.ctypes.data_as(ctypes.c_void_p),
        lat.ctypes.data_as(ctypes.c_void_p),
        h_host.ctypes.data_as(ctypes.c_void_p),
        out_host.ctypes.data_as(ctypes.c_void_p),
    )
    dt = time.time() - t
    if rc != 0:
        check("moe probe rc==0", False,
              probe.nc16_decode_last_error().decode()[:200])
    else:
        check("moe probe rc==0", True, f"{dt * 1e3:.1f}ms for {count} experts")

        # ---- compare h_host (post-activation w1 outputs) vs reference ----
        for i, info in enumerate(infos):
            h_ref = clamped_relu2_np(w1_refs[i] @ lat)
            h_gpu = h_host[i * 4096:(i + 1) * 4096]
            err = float(np.max(np.abs(h_gpu - h_ref)))
            scale = float(np.max(np.abs(h_ref))) or 1.0
            check(f"{info['tag']} w1 h_act max|err|<=2e-4", err <= TOL,
                  f"err={err:.3e} rel={err / scale:.3e}")

        # ---- compare out_host (combined router-weighted w2) vs reference ----
        out_ref = np.zeros(768, dtype=np.float32)
        for i in range(count):
            h_ref = clamped_relu2_np(w1_refs[i] @ lat)
            out_ref += top_w[i] * (w2_refs[i] @ h_ref)
        err = float(np.max(np.abs(out_host - out_ref)))
        scale = float(np.max(np.abs(out_ref))) or 1.0
        check("combined w2 out max|err|<=2e-4", err <= TOL,
              f"err={err:.3e} rel={err / scale:.3e}")

    probe.nc16_decode_v6_moe_probe_ctx_destroy(pctx)
    slab_buf.free()
    dense_buf.free()
    hal.close()
    arc.close()

    print(f"\n{len(PASS)} passed, {len(FAIL)} failed", flush=True)
    if FAIL:
        print("FAILED:", FAIL, flush=True)
        return 1
    print("ALL CHECKS PASS", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
