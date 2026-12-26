#!/usr/bin/env python3
"""1-workgroup sanitizer smoke driver for one v6 gpu kernel.

loads one sanitizer=all hsaco through the production LoomGpuHal, resolves one
exported kernel, cross-checks the reflected abi (nc16_hal_kernel_info) against
the kernel.def launch signature parsed from the .loom source, then dispatches
exactly ONE workgroup (grid 1x1x1) with minimal positive scalars and one
zeroed guard buffer per binding. under --sanitizer=all any out-of-bounds
access inside the kernel trips an in-kernel assertion and fails the submit.

this is a smoke gate, not a correctness test: inputs are synthetic (zeroed
buffers, scalar 1), so it proves abi wiring + prologue memory safety at
minimal scale only. real decode parity comes from tests/test_v6_gpu_dense.py.

modes:
  --list              cpu-only: print the export names parsed from the .loom
                      source that matches --hsaco (no hal, no gpu)
  --dry-run           cpu-only: print the exact dispatch arguments that would
                      be used (no hal, no gpu)
  default             real 1-wg dispatch on the gpu (requires exclusive gpu)

usage:
  python3 tests/run_v6_sanitizer_1wg.py --hsaco runtime/build/kernels/nc16_sfc_bf16.hsaco --list
  python3 tests/run_v6_sanitizer_1wg.py --hsaco ... --kernel sfc_bf16_shk2_gemv --dry-run
  timeout 30 python3 tests/run_v6_sanitizer_1wg.py --hsaco ... --kernel sfc_bf16_shk2_gemv
"""

from __future__ import annotations

import argparse
import ctypes
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

SCALAR_TYPES = {"index", "i32", "u32", "i64", "u64", "i16", "u16", "i8", "u8", "f32", "f64", "bf16"}
F32_ONE = 0x3F800000
F64_ONE = 0x3FF0000000000000


def find_loom_for_hsaco(hsaco: Path) -> Path:
    cand = REPO / "kernels" / "gpu" / (hsaco.stem + ".loom")
    if not cand.is_file():
        raise SystemExit(f"no .loom source for {hsaco.name}: expected {cand}")
    return cand


def parse_export(path: Path, export: str):
    """Return (scalars[(name,type)], buffers[name], workgroup_size_str) for one export."""
    src = path.read_text()
    m = re.search(r"kernel\.def\b[^\n]*?export\(\"" + re.escape(export) + r"\"\)", src)
    if not m:
        raise SystemExit(f"export {export!r} not found in {path.name}")
    li = src.find("launch(", m.end())
    if li < 0:
        raise SystemExit(f"export {export!r} has no launch( block in {path.name}")
    depth = 1
    i = li + len("launch(")
    start = i
    while i < len(src) and depth > 0:
        c = src[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                break
        i += 1
    params = src[start:i]
    parts, depth, cur = [], 0, ""
    for c in params:
        if c in "(<[":
            depth += 1
        elif c in ")>]":
            depth -= 1
        if c == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += c
    if cur.strip():
        parts.append(cur)
    scalars, bufs = [], []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        mm = re.match(r"(%\w+)\s*:\s*([A-Za-z0-9_<>]+)", p)
        if not mm:
            continue
        name, t = mm.group(1), mm.group(2)
        if t == "buffer":
            bufs.append(name)
        elif t in SCALAR_TYPES:
            scalars.append((name, t))
    wc = src.find("kernel.launch.config", m.end())
    wg = None
    if 0 <= wc < li:
        wm = re.search(r"workgroup_size\(([^)]*)\)", src[wc:li])
        if wm:
            wg = wm.group(1).replace(" ", "")
    return scalars, bufs, wg


def list_exports(path: Path) -> list[str]:
    src = path.read_text()
    return re.findall(r"kernel\.def\b[^\n]*?export\(\"([^\"]+)\"\)", src)


def scalar_value(t: str, int_value: int) -> int:
    if t == "f32":
        return F32_ONE
    if t == "f64":
        return F64_ONE
    if t == "bf16":
        return 0x3F80
    return int_value & 0xFFFFFFFFFFFFFFFF


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hsaco", required=True, help="path to a sanitizer=all .hsaco")
    ap.add_argument("--kernel", help="export name; default with --all runs every export")
    ap.add_argument("--all", action="store_true", help="run every export in the matching .loom")
    ap.add_argument("--list", action="store_true", help="cpu-only: list exports, no gpu")
    ap.add_argument("--dry-run", action="store_true", help="cpu-only: print dispatch args, no gpu")
    ap.add_argument("--buf-mib", type=float, default=1.0, help="guard buffer size per binding")
    ap.add_argument("--grid", default="1,1,1")
    ap.add_argument("--scalar-value", type=int, default=1, help="value for integer scalars")
    args = ap.parse_args()

    hsaco = Path(args.hsaco)
    if not hsaco.is_file():
        print(f"hsaco not found: {hsaco}")
        return 2
    loom = find_loom_for_hsaco(hsaco)

    if args.list:
        for name in list_exports(loom):
            print(name)
        return 0

    if args.kernel:
        exports = [args.kernel]
    elif args.all:
        exports = list_exports(loom)
    else:
        print("specify --kernel NAME or --all (or --list)")
        return 2

    grid = tuple(int(x) for x in args.grid.split(","))
    if len(grid) != 3 or any(g < 1 for g in grid):
        print(f"bad --grid {args.grid}")
        return 2
    buf_bytes = int(args.buf_mib * 1024 * 1024)

    plan = []
    for name in exports:
        scalars, bufs, wg = parse_export(loom, name)
        svals = [scalar_value(t, args.scalar_value) for _n, t in scalars]
        plan.append((name, scalars, bufs, wg, svals))

    if args.dry_run:
        print(f"hsaco={hsaco}")
        print(f"loom={loom}")
        print(f"grid={grid} buf_bytes={buf_bytes} bindings_per_kernel=len(bufs)")
        for name, scalars, bufs, wg, svals in plan:
            print(f"kernel={name} workgroup_size={wg} grid={grid}")
            print(f"  scalars({len(scalars)}): " +
                  ", ".join(f"{n}:{t}={v:#x}" for (n, t), v in zip(scalars, svals)))
            print(f"  bindings({len(bufs)}): " +
                  ", ".join(f"{b}=(guard_buf,off=0,len=0->whole {buf_bytes}B zeroed)" for b in bufs))
        return 0

    # ---- real gpu path below (exclusive gpu required) ----
    import numpy as np
    from engine import runtime_bridge as rb

    hal = rb.LoomGpuHal()
    tag = hsaco.stem
    # load_hsaco returns the executable handle (non-zero on success) and raises
    # RuntimeError carrying the HAL last_error on failure.
    try:
        hal.load_hsaco(tag, hsaco)
    except RuntimeError as e:
        print(f"load_hsaco failed: {e}")
        return 1

    fails = 0
    for name, scalars, bufs, wg, svals in plan:
        try:
            khandle = hal.lookup_kernel(tag, name)
            if not khandle:
                print(f"1WG {name}: FAIL lookup returned null")
                fails += 1
                continue
            cb = ctypes.c_uint32(0)
            np_ = ctypes.c_uint32(0)
            nb = ctypes.c_uint32(0)
            if hal._lib.nc16_hal_kernel_info(
                    ctypes.c_void_p(int(khandle)),
                    ctypes.byref(cb), ctypes.byref(np_), ctypes.byref(nb)) != 0:
                print(f"1WG {name}: FAIL kernel_info: {hal.last_error()}")
                fails += 1
                continue
            if int(np_.value) != len(scalars) or int(nb.value) != len(bufs):
                print(f"1WG {name}: FAIL abi mismatch reflected params={int(np_.value)} "
                      f"bindings={int(nb.value)} const_bytes={int(cb.value)} vs loom "
                      f"scalars={len(scalars)} bufs={len(bufs)}")
                fails += 1
                continue
            guards = []
            for _b in bufs:
                g = hal.alloc_buffer(buf_bytes, min_alignment=4096)
                g.u8()[:] = 0
                guards.append(g)
            bindings = [(g, 0, 0) for g in guards]
            hal.batch_begin()
            hal.batch_dispatch(int(khandle), grid, svals, bindings, barrier_after=True)
            hal.batch_submit_and_wait()
            err = hal.last_error()
            if err:
                print(f"1WG {name}: FAIL post-wait error: {err[:200]}")
                fails += 1
            else:
                print(f"1WG {name}: OK params={int(np_.value)} bindings={int(nb.value)} "
                      f"const_bytes={int(cb.value)} grid={grid} wg={wg}")
            for g in guards:
                g.free()
        except Exception as e:  # dispatch/submit raised
            print(f"1WG {name}: FAIL exception: {str(e)[:200]}")
            fails += 1
    hal.close()
    print(f"1WG summary: {len(plan) - fails}/{len(plan)} clean")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
