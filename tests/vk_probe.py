#!/usr/bin/env python3
"""Single-shape Verify-K probe for fast kernel iteration (<= ~2 min per shape).

Reuses the exact harness of tests/bench_verify_k_72l.py so numbers are directly
comparable to that benchmark, but lets you pick one shape and a subset of K.

  tests/vk_probe.py --shape gdp_in --k 16
  tests/vk_probe.py --shape gdp_in --k 8,16 --variant direct,ksplit
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench_verify_k_72l as B  # noqa: E402

# name -> (fn, kwargs) ; fn is bench_bf16_direct / bench_bf16_ksplit / others
SHAPES = {
    "gdp_in": ("direct", dict(n=18528, k=3072, n_copies=3, act_mode=0)),
    "gdp_in_ks": ("ksplit", dict(n=18528, k=3072, ks=4, n_copies=3, combine_mode="linear")),
    "gdp_in_ks2": ("ksplit", dict(n=18528, k=3072, ks=2, n_copies=3, combine_mode="linear")),
    "gdp_in_ks8": ("ksplit", dict(n=18528, k=3072, ks=8, n_copies=3, combine_mode="linear")),
    "dense_w1": ("direct", dict(n=12288, k=3072, n_copies=4, act_mode=1)),
    "dense_w1_ks": ("ksplit", dict(n=12288, k=3072, ks=4, n_copies=4, combine_mode="relu2")),
    "gdp_wo": ("ksplit", dict(n=3072, k=1536, ks=4, n_copies=28, combine_mode="hc_write")),
    "rt_dn_ks8": ("ksplit", dict(n=1280, k=3072, ks=8, n_copies=40, combine_mode="linear")),
    "rt_dn_ks16b": ("ksplit", dict(n=1280, k=3072, ks=16, n_copies=40, combine_mode="linear")),
    "dsa_qkv_ks8": ("ksplit", dict(n=5248, k=3072, ks=8, n_copies=8, combine_mode="linear")),
    "dsa_wo_ks4": ("ksplit", dict(n=3072, k=4096, ks=4, n_copies=12, combine_mode="hc_write")),
    "dsa_wo_ks8": ("ksplit", dict(n=3072, k=4096, ks=8, n_copies=12, combine_mode="hc_write")),
    "r_up_ks8": ("ksplit", dict(n=3072, k=768, ks=8, n_copies=56, combine_mode="hc_write")),
    "shared_w1_ks4ref": ("ksplit", dict(n=4096, k=3072, ks=4, n_copies=10, combine_mode="relu2")),
    "shared_w1_ks8": ("ksplit", dict(n=4096, k=3072, ks=8, n_copies=10, combine_mode="relu2")),
    "shared_w1_ks16": ("ksplit", dict(n=4096, k=3072, ks=16, n_copies=10, combine_mode="relu2")),
    "dsa_qkv_ks16": ("ksplit", dict(n=5248, k=3072, ks=16, n_copies=8, combine_mode="linear")),
    "rt_dn_k4": ("ksplit", dict(n=1280, k=3072, ks=4, n_copies=30, combine_mode="linear")),
    "rt_dn_k16": ("ksplit", dict(n=1280, k=3072, ks=16, n_copies=30, combine_mode="linear")),
    "r_up_k4": ("ksplit", dict(n=3072, k=768, ks=4, n_copies=56, combine_mode="hc_write")),
    "r_up_k16": ("ksplit", dict(n=3072, k=768, ks=16, n_copies=56, combine_mode="hc_write")),
    "dsa_qkv_k4": ("ksplit", dict(n=5248, k=3072, ks=4, n_copies=8, combine_mode="linear")),
    "dsa_qkv_k16": ("ksplit", dict(n=5248, k=3072, ks=16, n_copies=8, combine_mode="linear")),
    "shared_w1": ("ksplit", dict(n=4096, k=3072, ks=4, n_copies=10, combine_mode="relu2")),
    "rt_dn": ("ksplit", dict(n=1280, k=3072, ks=4, n_copies=30, combine_mode="linear")),
    "r_up": ("ksplit", dict(n=3072, k=768, ks=4, n_copies=56, combine_mode="hc_write")),
    "dsa_qkv": ("ksplit", dict(n=5248, k=3072, ks=4, n_copies=8, combine_mode="linear")),
    "dsa_wo": ("ksplit", dict(n=3072, k=4096, ks=4, n_copies=12, combine_mode="hc_write")),
    "dense_w2": ("w2zskip", dict(n=3072, k=12288, n_copies=8)),
    "shared_w2": ("w2zskip", dict(n=3072, k=4096, n_copies=16)),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", required=True, choices=sorted(SHAPES))
    ap.add_argument("--k", default="16")
    ap.add_argument("--variant", default="", help="restrict ksplit/direct variants")
    ap.add_argument("--tag", default="")
    ap.add_argument("--suffix", default="", help="direct-variant kernel name suffix, e.g. w")
    ap.add_argument("--act", type=int, default=-1, help="override act_mode")
    ap.add_argument("--kern", default="", help="force a direct-variant kernel symbol")
    args = ap.parse_args()

    dpm = B.check_gpu_ready()
    k_vals = [int(v) for v in args.k.split(",") if v.strip()]
    kind, kw = SHAPES[args.shape]
    if args.tag:
        print(f"### tag={args.tag}")
    print(f"=== probe {args.shape} ({kind}) K={k_vals} DPM={dpm} ===", flush=True)

    if kind == "direct":
        if args.act >= 0:
            kw = dict(kw, act_mode=args.act)
        res = B.bench_bf16_direct(k_vals=k_vals, kern_suffix=args.suffix,
                                  kern_override=args.kern, **kw)
        for k in k_vals:
            us, mb = res[k]
            print(
                f"  direct   K={k:2d} {us:8.1f} us/layer {us/1e3:7.3f} ms/x32 "
                f"{mb/us*1e3:7.1f} GB/s ({mb:.1f} MB)",
                flush=True,
            )
    elif kind == "ksplit":
        res = B.bench_bf16_ksplit(k_vals=k_vals, **kw)
        for k in k_vals:
            us, mb = res[k]
            print(
                f"  ksplit   K={k:2d} {us:8.1f} us/layer {us/1e3:7.3f} ms/x28 "
                f"{mb/us*1e3:7.1f} GB/s ({mb:.1f} MB)",
                flush=True,
            )
    else:
        res = B.bench_bf16_w2_zskip(k_vals=k_vals, **kw)
        for k in k_vals:
            print(f"  w2zskip  K={k:2d} {res[k]:8.1f} us/copy", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
