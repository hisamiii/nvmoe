#!/usr/bin/env python3
"""Live /dev/accel/accel0 bit-exact parity on REAL v7.nc16 dense/expert slabs (#1094)."""
from __future__ import annotations
import argparse, ctypes, json, os, pathlib, sys
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.npu_prefill_child import V7NpuRepackLib
from engine.npu_prefill import XdnaNpuHal, XDNA_HAL_SO

KDIR = ROOT / "runtime" / "build" / "npu_kernels"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get(
        "NC16_V7_MODEL", str(ROOT / "models" / "nemochonk-nano-95b-mxfp4-v7.nc16")))
    ap.add_argument("--out", default=str(ROOT / "results" / "1094" / "live_parity.json"))
    args = ap.parse_args()
    repack = V7NpuRepackLib(args.model, n_threads=28)
    hal = XdnaNpuHal(device_uri="xdna://0?columns=8", require_gpu_idle=True)
    lib = repack.lib
    u64p = ctypes.POINTER(ctypes.c_uint64)
    lib.nc16_v7_test_huf_parity.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p, u64p]
    lib.nc16_v7_test_huf_parity.restype = ctypes.c_int
    lib.nc16_v7_test_shk2_parity.argtypes = [ctypes.c_void_p, ctypes.c_char_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p, u64p, ctypes.c_uint32]
    lib.nc16_v7_test_shk2_parity.restype = ctypes.c_int
    lib.nc16_v7_repack_last_error.restype = ctypes.c_char_p
    ok = True
    try:
        xc = ctypes.c_void_p(hal._handle)
        hal_path = str(XDNA_HAL_SO).encode()
        kh_w1 = hal.load_kernel(KDIR / "nc16_v7_huf_pair_w1_fast.xdna", "nc16_v7_huf_pair_w1_fast")
        kh_w2 = hal.load_kernel(KDIR / "nc16_v7_huf_pair_w2_fast.xdna", "nc16_v7_huf_pair_w2_fast")
        kh_shk = hal.load_kernel(KDIR / "nc16_v7_shk2_dense_fast.xdna", "nc16_v7_shk2_dense_fast")
        out = {}
        print("=== HUF_PAIR W1/W2 live parity (real v7.nc16 slabs) ===")
        huf_rows = []
        for moe, exp in [(0, 0), (5, 7), (13, 123), (27, 511), (12, 255)]:
            st = (ctypes.c_uint64 * 48)()
            rc = lib.nc16_v7_test_huf_parity(repack.ctx, moe, exp, xc,
                                             ctypes.c_void_p(kh_w1),
                                             ctypes.c_void_p(kh_w2), hal_path, st)
            if rc != 0:
                print(f"  moe={moe} exp={exp}: FAIL rc={rc} err={lib.nc16_v7_repack_last_error().decode()}")
                ok = False
                continue
            d = {"moe": moe, "exp": exp, "n_alive": int(st[0]), "slab_bytes": int(st[1]),
                 "w1_native_layout_mism": int(st[2]), "w1_remap_mism": int(st[3]), "w1_bytes": int(st[4]),
                 "w2_native_layout_mism": int(st[5]), "w2_remap_mism": int(st[6]), "w2_bytes": int(st[7]),
                 "w1_npu_dev_ms": st[8] / 1e6, "w1_npu_wall_ms": st[9] / 1e6, "w1_pack_ms": st[10] / 1e6,
                 "w2_npu_dev_ms": st[11] / 1e6, "w2_npu_wall_ms": st[12] / 1e6, "w2_pack_ms": st[13] / 1e6,
                 "cpu_ref_singlethread_ms": st[14] / 1e6, "w2_dead_cols": int(st[15]),
                 "w1_lut_tid": int(st[16]), "w2_lut_tid": int(st[17]),
                 "w2_deadcols_fixed_pkts": int(st[18])}
            huf_rows.append(d)
            if d["w1_remap_mism"] != 0 or d["w2_remap_mism"] != 0:
                ok = False
            print(f"  moe={moe:2d} exp={exp:3d} n_alive={d['n_alive']:4d} | "
                  f"W1 raw_layout_mism={d['w1_native_layout_mism']}/{d['w1_bytes']} "
                  f"ref_layout_mism={d['w1_remap_mism']} | "
                  f"W2 raw_layout_mism={d['w2_native_layout_mism']}/{d['w2_bytes']} "
                  f"ref_layout_mism={d['w2_remap_mism']} deadcols={d['w2_dead_cols']} | "
                  f"W1 {d['w1_npu_dev_ms']:.3f}ms dev/{d['w1_npu_wall_ms']:.3f}ms wall "
                  f"(pack {d['w1_pack_ms']:.3f}ms) W2 {d['w2_npu_dev_ms']:.3f}ms dev/"
                  f"{d['w2_npu_wall_ms']:.3f}ms wall (pack {d['w2_pack_ms']:.3f}ms) "
                  f"cpu_ref_1thr={d['cpu_ref_singlethread_ms']:.2f}ms")
        out["huf"] = huf_rows

        print("\n=== SHK2 dense_fast live parity (real v7.nc16 dense tensors) ===")
        shk_rows = []
        for name in ["layers.0.attention.w_decay.weight", "layers.0.attention.w_beta.weight",
                     "layers.0.attention.wq.weight", "layers.12.shared_experts.w1.weight",
                     "layers.12.routed_expert_down_proj.weight", "layers.12.attention.wo.weight",
                     "layers.12.attention.indexer.weights_proj.weight"]:
            row = {"name": name}
            for mask in (0, 1):
                st = (ctypes.c_uint64 * 16)()
                rc = lib.nc16_v7_test_shk2_parity(repack.ctx, name.encode(), xc,
                                                  ctypes.c_void_p(kh_shk), hal_path, st, mask)
                tag = "masked" if mask else "real"
                row[tag] = {"rc": rc, "N": int(st[0]), "K": int(st[1]), "checked_bytes": int(st[2]),
                            "mism_bytes": int(st[3]), "mism_blocks": int(st[4]), "esc_hits": int(st[5]),
                            "shift_mode": int(st[6]), "pack_ms": st[7] / 1e6, "npu_dev_ms": st[8] / 1e6,
                            "npu_wall_ms": st[9] / 1e6, "cpu_ref_ms": st[10] / 1e6}
            r, m = row["real"], row["masked"]
            shk_rows.append(row)
            print(f"  {name:44s} N={r['N']:5d} K={r['K']} shift={r['shift_mode']} "
                  f"real: rc={r['rc']:3d} mism={r['mism_bytes']}/{r['checked_bytes']} esc={r['esc_hits']} | "
                  f"masked_esc: rc={m['rc']:3d} mism={m['mism_bytes']}/{m['checked_bytes']} | "
                  f"npu={r['npu_dev_ms']:.2f}ms dev/{r['npu_wall_ms']:.2f}ms wall "
                  f"pack={r['pack_ms']:.2f}ms cpu_ref={r['cpu_ref_ms']:.2f}ms")
            if r["rc"] == 0 and r["mism_bytes"] != 0:
                print(f"    -> NOT BIT-EXACT: escapes={r['esc_hits']} (missing bit-31 cold path), "
                      f"masked_esc mism={m['mism_bytes']} (shift={r['shift_mode']})")
        out["shk2"] = shk_rows
        pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(args.out).write_text(json.dumps(out, indent=2))
    finally:
        repack.release_xdna()
        hal.close()
        repack.close()
        fds = {}
        for p in pathlib.Path("/proc/self/fd").iterdir():
            try:
                t = os.readlink(p)
            except OSError:
                continue
            if "/dev/kfd" in t or "/dev/accel" in t:
                fds[str(p)] = t
        print("open device fds after close:", fds)
        if fds:
            ok = False
    print(f"[PARITY GATE] HUF W1/W2 ref-layout bit-exact={'PASS' if ok else 'FAIL'}; "
          f"SHK2 real-data bit-exact=FAIL (escapes/COL/K4096) -- escalate .xdna to neon-high")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
