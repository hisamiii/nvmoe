#!/usr/bin/env python3
"""Live E2E v7.nc16 pure-NPU prefill benchmark + instrumented profile (#1094).

Runs run_v7_pure_npu_prefill in an isolated child per L, records wall/cpu/RAPL/RSS,
per-category timings via method instrumentation, and saves parity outputs.
"""
from __future__ import annotations
import argparse, ctypes, json, os, pathlib, resource, subprocess, sys, time
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = pathlib.Path("/home/q/Development/Projects/nemochonk-16g")
sys.path.insert(0, str(ROOT))
import numpy as np

RAPL = "/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj"

def read_rapl():
    try:
        return int(open(RAPL).read().strip())
    except PermissionError:
        r = subprocess.run(["doas", "-n", "cat", RAPL], capture_output=True, text=True)
        if r.returncode != 0:
            return None
        return int(r.stdout.strip())
    except Exception:
        return None

def child(args):
    import engine.npu_prefill_child as child_mod
    from engine.npu_prefill import XdnaNpuHal, XdnaNpuPrefillDriver
    prof = {
        "dense_npu_s": 0.0, "dense_calls": 0, "dense4k_calls": 0,
        "dense_f32_s": 0.0, "dense_f32_calls": 0,
        "moe_prefetch_start_s": 0.0, "moe_run_s": 0.0, "moe_calls": 0,
        "moe_bytes_read": 0, "moe_io_repack_s": 0.0, "moe_npu_exec_s": 0.0, "moe_inner_wall_s": 0.0,
        "gdp_cpu_s": 0.0, "dsa_cpu_s": 0.0, "aux_cpu_s": 0.0,
        "npu_kern_by_name": {}, "dense_by_weight": [],
    }
    libcls = child_mod.V7NpuRepackLib
    def wrap_time(cls, name, key, is_dense=False):
        orig = getattr(cls, name)
        def f(self, *a, **kw):
            t0 = time.perf_counter()
            r = orig(self, *a, **kw)
            dt = time.perf_counter() - t0
            if is_dense:
                km = list(a[3]) if len(a) > 3 else []
                prof["dense_by_weight"].append({"names": km, "M": int(a[2].shape[0]), "s": dt,
                    "N": sum(self.dense_shape(x)[0] for x in km), "K": int(a[2].shape[1])})
            prof[key] = prof.get(key, 0.0) + dt
            return r
        setattr(cls, name, f)
    wrap_time(libcls, "dense_f32", "dense_f32_s")
    orig_dense = libcls.run_dense_linear_npu
    def w_dense(self, drv, xdna_ctx, x, names, out_slot=None):
        t0 = time.perf_counter(); r = orig_dense(self, drv, xdna_ctx, x, names, out_slot); dt = time.perf_counter() - t0
        prof["dense_npu_s"] += dt; prof["dense_calls"] += 1
        prof["dense_by_weight"].append({"names": list(names), "M": int(x.shape[0]), "K": int(x.shape[1]), "s": dt,
            "N": sum(self.dense_shape(x)[0] for x in names)})
        return r
    libcls.run_dense_linear_npu = w_dense
    orig_mps = libcls.moe_prefetch_start
    def w_mps(self, *a, **kw):
        t0 = time.perf_counter(); r = orig_mps(self, *a, **kw); dt = time.perf_counter() - t0
        prof["moe_prefetch_start_s"] += dt; return r
    libcls.moe_prefetch_start = w_mps
    orig_mrp = libcls.moe_run_prefetched
    def w_mrp(self, *a, **kw):
        t0 = time.perf_counter(); r = orig_mrp(self, *a, **kw); dt = time.perf_counter() - t0
        st = r[1]
        prof["moe_run_s"] += dt; prof["moe_calls"] += 1
        prof["moe_bytes_read"] += int(st.bytes_read)
        prof["moe_io_repack_s"] += float(st.io_repack_sec)
        prof["moe_npu_exec_s"] += float(st.npu_exec_sec)
        prof["moe_inner_wall_s"] += float(st.wall_sec)
        return r
    libcls.moe_run_prefetched = w_mrp
    for nm in ["gdp_recurrence_proj_f32","pack_gdp_inputs_proj_into_ptr","pack_gdp_inputs_proj_warm_into_ptr","unpack_gdp_outputs_from_ptr","pack_gdp_inputs","unpack_gdp_outputs"]:
        if hasattr(libcls, nm): wrap_time(libcls, nm, "gdp_cpu_s")
    for nm in ["dsa_causal_f32","pack_dsa_q_into_ptr","pack_dsa_kv_causal_into_ptr","pack_dsa_kv_window_into_ptr","unpack_fast_dsa_o_from_ptr","pack_dsa_kv_fp8"]:
        if hasattr(libcls, nm): wrap_time(libcls, nm, "dsa_cpu_s")
    for nm in ["hc_read_rmsnorm","hc_write_inplace","hc_write_read_rmsnorm_inplace","bf16_add_hc_write_inplace","clamped_relu2_inplace","rmsnorm_bf16","router_top10","bf16_round_f32","read_embeddings_f32"]:
        if hasattr(libcls, nm): wrap_time(libcls, nm, "aux_cpu_s")

    # instrument XDNA dispatch_sync by kernel name
    orig_load = XdnaNpuHal.load_kernel
    kh_names = {}
    def w_load(self, elf_path, export_name):
        kh = orig_load(self, elf_path, export_name)
        kh_names[int(kh)] = pathlib.Path(elf_path).name
        return kh
    XdnaNpuHal.load_kernel = w_load
    orig_ds = XdnaNpuHal.dispatch_sync
    def w_ds(self, kernel_handle, *a, **kw):
        t0 = time.perf_counter(); r = orig_ds(self, kernel_handle, *a, **kw); dt = time.perf_counter() - t0
        nm = kh_names.get(int(kernel_handle), str(kernel_handle))
        ent = prof["npu_kern_by_name"].setdefault(nm, {"wall_s": 0.0, "n": 0})
        ent["wall_s"] += dt; ent["n"] += 1
        return r
    XdnaNpuHal.dispatch_sync = w_ds

    L = args.lengths
    rng = np.random.default_rng(1094)
    all_ids = rng.integers(0, 262144, size=8192, dtype=np.int32)
    ids = np.ascontiguousarray(all_ids[:L], dtype=np.int32)
    nc16 = pathlib.Path(args.model)
    tap = {"expert_ids": np.empty((L, 28, 10), dtype=np.uint16)}
    e0 = read_rapl()
    cpu0 = os.times()
    t0 = time.perf_counter()
    res = child_mod.run_v7_pure_npu_prefill(nc16, ids, trace_tap=tap)
    wall = time.perf_counter() - t0
    cpu1 = os.times(); e1 = read_rapl()
    cpu_s = (cpu1.user - cpu0.user) + (cpu1.system - cpu0.system)
    hblk = np.ascontiguousarray(tap["h_block"], dtype=np.float32)
    vmf = [l for l in open("/proc/self/status") if l.startswith("VmHWM")]
    peak_rss_kib = int(vmf[0].split()[1]) if vmf else 0
    fds = {}
    for p in pathlib.Path("/proc/self/fd").iterdir():
        try: t = os.readlink(p)
        except OSError: continue
        if "/dev/kfd" in t or "/dev/accel" in t: fds[str(p)] = t
    out_dir = pathlib.Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / f"L{L}.npz", final_streams=res["final_streams"], gdp_state_f32=res["gdp_state_f32"],
             dsa_kv_fp8=res["dsa_kv_fp8"], h_block=hblk, expert_ids=tap["expert_ids"])
    finite = bool(np.all(np.isfinite(res["final_streams"])) and np.all(np.isfinite(res["gdp_state_f32"])) and np.all(np.isfinite(hblk)))
    rec = {
        "L": L, "wall_s": wall, "tok_s": L / wall, "cpu_s": cpu_s, "cpu_pct": 100.0 * cpu_s / wall,
        "pkg_w": (((e1 - e0) / 1e6) / wall) if (e0 is not None and e1 is not None) else None,
        "peak_rss_gib": peak_rss_kib / 1048576.0, "finite": finite,
        "npu_dispatches": int(res.get("npu_dispatches", 0)),
        "prof": prof, "residual_s": wall - (prof["dense_npu_s"] + prof["dense_f32_s"] + prof["moe_run_s"] + prof["gdp_cpu_s"] + prof["dsa_cpu_s"] + prof["aux_cpu_s"]),
        "open_device_fds": fds,
    }
    print("RESULT_JSON:" + json.dumps(rec), flush=True)
    return (0 if not fds else 3)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "nemochonk-nano-95b-mxfp4-v7.nc16"))
    ap.add_argument("--lengths", type=int, nargs="+", default=[512,1024,2048,4096,8192])
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "1094" / "baseline"))
    ap.add_argument("--json-out", default=str(ROOT / "results" / "1094" / "baseline_e2e.json"))
    ap.add_argument("--child-L", type=int, default=0)
    args = ap.parse_args()
    if args.child_L:
        args.lengths = args.child_L
        sys.exit(child(args))
    records = []
    for L in args.lengths:
        print(f"=== L={L} ===", flush=True)
        r = subprocess.run([sys.executable, __file__, "--model", args.model, "--out-dir", args.out_dir, "--child-L", str(L)],
                           capture_output=True, text=True)
        rec = None
        for line in r.stdout.splitlines():
            if line.startswith("RESULT_JSON:"):
                rec = json.loads(line[len("RESULT_JSON:"):])
        if r.returncode != 0 or rec is None:
            print("FAILED L=", L, "rc=", r.returncode, r.stderr[-3000:], flush=True)
            sys.exit(1)
        p = rec["prof"]
        print(f"  L={L}: wall={rec['wall_s']:.3f}s ({rec['tok_s']:.1f} tok/s) dense_npu={p['dense_npu_s']:.3f}s "
              f"moe_run={p['moe_run_s']:.3f}s gdp_cpu={p['gdp_cpu_s']:.3f}s dsa_cpu={p['dsa_cpu_s']:.3f}s "
              f"aux_cpu={p['aux_cpu_s']:.3f}s dense_f32={p['dense_f32_s']:.3f}s residual={rec['residual_s']:.3f}s "
              f"cpu={rec['cpu_s']:.1f}s({rec['cpu_pct']:.0f}%) pkgW={rec['pkg_w']} rss={rec['peak_rss_gib']:.2f}GiB "
              f"finite={rec['finite']} moe_GB/s={p['moe_bytes_read']/1e9/max(p['moe_run_s'],1e-6):.2f} fds={rec['open_device_fds']}", flush=True)
        records.append(rec)
    pathlib.Path(args.json_out).write_text(json.dumps(records, indent=2))
    print("saved", args.json_out)

if __name__ == "__main__":
    main()
