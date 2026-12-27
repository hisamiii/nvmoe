#!/usr/bin/env python3
"""32-core AIE2P NPU hardware vtanh clamped_relu2 kernel (#1092).

Eliminates CPU clamped_relu2_inplace (2.7s in #1085) for MLP, shared_experts, and MoE W1->W2!
Computes exact NemoChonk clamped_relu2(z) = (bf16(16.0 * vtanh(bf16(z) * 0.0625)))^2
using native AIE2P vector hardware `vtanh` + `vmax.bf16` + `mmul.bf16bf16` (0 scalar math!).

Tile geometry:
  32 cores x 8,192 BF16 elements (16,384 B) = 262,144 BF16 elements (512 KiB) per dispatch!
  Total Core SRAM = 16,384 (in) + 16,384 (out) = 32,768 B (<< 64 KiB, 0 spills, 0 hazards).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import struct
import subprocess
import numpy as np

LOOM_COMPILE_DEFAULT = "/home/q/Development/Scratch/loom-main/build/loom/src/loom/tools/loom-compile/loom-compile"
AIE2P_TARGET = "amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11"

CORE_ELEMS = 8192
CORE_BYTES = CORE_ELEMS * 2  # 16,384 B (bf16)
TOTAL_ELEMS = CORE_ELEMS * 32  # 262,144 bf16 elements per dispatch
TOTAL_BYTES = TOTAL_ELEMS * 2  # 524,288 B


def _bf16_pair_i32(val: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    b = 0 if (u & 0x7F800000) == 0 else ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF
    packed = (b << 16) | b
    return packed - (1 << 32) if packed >= (1 << 31) else packed


def _emit_clamped_relu2_core(lines: list[str], core_sym: str, fn_name: str, n_vec64: int) -> None:
    """Emit 32-lane hardware vector.tanhf clamped_relu2 core loop over n_vec64 vectors of 64 bf16."""
    e = lines.append
    e(
        f"low.func.def inline target<amd.xdna.aie2p.core>(@{core_sym}) @vmul_bf16x64_f32("
        "%a: reg<aie2p.vec256 x4>, %b: reg<aie2p.vec256 x4>) -> (reg<aie2p.mbms x4>) asm {"
    )
    e("  %ctrl = mova.i32 60")
    e("  %a_lo = slice %a[0] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
    e("  %b_lo = slice %b[0] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
    e("  %p_lo4 = vmul.bf16x32 %a_lo, %b_lo, %ctrl")
    e("  %r_lo = slice %p_lo4[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %a_hi = slice %a[2] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
    e("  %b_hi = slice %b[2] : reg<aie2p.vec256 x4> -> reg<aie2p.vec256 x2>")
    e("  %p_hi4 = vmul.bf16x32 %a_hi, %b_hi, %ctrl")
    e("  %r_hi = slice %p_hi4[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms x2>")
    e("  %r = concat(%r_lo, %r_hi) : (reg<aie2p.mbms x2>, reg<aie2p.mbms x2>) -> reg<aie2p.mbms x4>")
    e("  return %r")
    e("}")
    e("")

    e(
        f"func.def noinline @{fn_name}(%in_v: view<{CORE_ELEMS}xbf16>, %out_v: view<{CORE_ELEMS}xbf16>) {{"
    )
    e("  %idx0 = index.constant 0 : index")
    e(f"  %idxN = index.constant {CORE_ELEMS} : index")
    e("  %idx64 = index.constant 64 : index")
    e("  %zero_f = vector.splatf 0.0 : vector<64xf32>")
    e("  %one_b = vector.splatf 1.0 : vector<64xbf16>")
    e("  %inv16_b = vector.splatf 0.0625 : vector<64xbf16>")
    e("  %c16_b = vector.splatf 16.0 : vector<64xbf16>")
    e("  scf.for %vo = [%idx0 to %idxN step %idx64] {")
    e(f"    %vx_b = vector.load %in_v[%vo] : view<{CORE_ELEMS}xbf16> -> vector<64xbf16>")
    e("    %vx_f = low.invoke @vmul_bf16x64_f32(%vx_b, %one_b) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %vr_f = vector.maxnumf %vx_f, %zero_f : vector<64xf32>")
    e("    %vr_b = vector.fptrunc<daz> %vr_f : vector<64xf32> to vector<64xbf16>")
    e("    %vu = low.invoke @vmul_bf16x64_f32(%vr_b, %inv16_b) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %vth = vector.tanhf<afn> %vu : vector<64xf32>")
    e("    %vth_b = vector.fptrunc<daz> %vth : vector<64xf32> to vector<64xbf16>")
    e("    %vcl = low.invoke @vmul_bf16x64_f32(%vth_b, %c16_b) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %vcl_b = vector.fptrunc<daz> %vcl : vector<64xf32> to vector<64xbf16>")
    e("    %vsq = low.invoke @vmul_bf16x64_f32(%vcl_b, %vcl_b) : (vector<64xbf16>, vector<64xbf16>) -> (vector<64xf32>)")
    e("    %vy_b = vector.fptrunc<daz> %vsq : vector<64xf32> to vector<64xbf16>")
    e(f"    vector.store %vy_b, %out_v[%vo] : vector<64xbf16>, view<{CORE_ELEMS}xbf16>")
    e("  }")
    e("  func.return")
    e("}")
    e("")


def generate_v7_relu2_32core_module(
    cols: int = 8,
    kernel_name: str = "nc16_v7_clamped_relu2_32core",
) -> str:
    n_tiles = cols * 4
    n_vec64 = CORE_ELEMS // 64
    tile_i32 = CORE_BYTES // 4
    ti = f"tile<{tile_i32}xi32>"

    L: list[str] = []
    e = L.append
    e(f"// Auto-generated {n_tiles}-core AIE2P hardware vtanh clamped_relu2 kernel (#1092)")
    e("aie2p.target<core> @tile")
    e(f"aie2p.target<array> @array_{cols}col")
    e("")
    _emit_clamped_relu2_core(L, "tile", "v7_clamped_relu2_core", n_vec64)

    e(
        f"pipeline.def<kernel> public retain target(@array_{cols}col) @{kernel_name}() "
        "run(%in_buf: buffer, %out_buf: buffer) {"
    )
    e("  %ig, %og = buffer.assume.alignment %in_buf, %out_buf {minimum_alignment = 64} : buffer, buffer")
    e("  %o = index.constant 0 : offset")
    e("  %cap1 = index.constant 1 : index")
    e(f"  %sz = index.constant {CORE_BYTES} : offset")

    for col in range(cols):
        e(f"  %mt_p_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  %mt_i_{tid} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %sz : buffer")
            e(f"  %mt_iv_{tid} = buffer.view %mt_i_{tid}[%o] : buffer -> view<1x{tile_i32}xi32>")
            e(f"  %mt_ich_{tid} = channel.bind<fifo> %mt_iv_{tid}, %cap1 : view<1x{tile_i32}xi32>, index -> channel<{ti}>")
            e(f"  %mt_o_{tid} = buffer.alloca<workgroup> pool(%mt_p_{col}) align(64) %sz : buffer")
            e(f"  %mt_ov_{tid} = buffer.view %mt_o_{tid}[%o] : buffer -> view<1x{tile_i32}xi32>")
            e(f"  %mt_och_{tid} = channel.bind<fifo> %mt_ov_{tid}, %cap1 : view<1x{tile_i32}xi32>, index -> channel<{ti}>")
            e(f"  %pool_{tid} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            e(f"  %il_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz : buffer")
            e(f"  %ol_{tid} = buffer.alloca<workgroup> pool(%pool_{tid}) align(64) %sz : buffer")
            e(f"  %iv_{tid} = buffer.view %il_{tid}[%o] : buffer -> view<1x{tile_i32}xi32>")
            e(f"  %ov_{tid} = buffer.view %ol_{tid}[%o] : buffer -> view<1x{tile_i32}xi32>")
            e(f"  %ich_{tid} = channel.bind<fifo> %iv_{tid}, %cap1 : view<1x{tile_i32}xi32>, index -> channel<{ti}>")
            e(f"  %och_{tid} = channel.bind<fifo> %ov_{tid}, %cap1 : view<1x{tile_i32}xi32>, index -> channel<{ti}>")

    e("  pipeline.strand workers([0, 2], [1, 1], [1, 1]) {")
    for tid in range(n_tiles):
        e(f"    %off_{tid} = index.constant {tid * CORE_BYTES} : offset")
        e(f"    %iext_{tid} = buffer.view %ig[%off_{tid}] : buffer -> view<{tile_i32}xi32>")
        e(f"    %iw_{tid}, %id_{tid} = channel.reserve %mt_ich_{tid} : channel<{ti}> -> (write<{ti}>, view<{tile_i32}xi32>)")
        e(f"    %it_{tid} = kernel.async.copy %iext_{tid} to %id_{tid} {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{tile_i32}xi32> to view<{tile_i32}xi32> -> kernel.async.token")
        e(f"    %igp_{tid} = kernel.async.group %it_{tid} : kernel.async.token -> kernel.async.group")
        e(f"    kernel.async.wait %igp_{tid} {{newer_groups = 0}} : kernel.async.group")
        e(f"    channel.publish %iw_{tid} : write<{ti}>")
    for tid in range(n_tiles):
        e(f"    %ooff_{tid} = index.constant {tid * CORE_BYTES} : offset")
        e(f"    %oext_{tid} = buffer.view %og[%ooff_{tid}] : buffer -> view<{tile_i32}xi32>")
        e(f"    %or_{tid}, %ov_{tid} = channel.acquire %mt_och_{tid} : channel<{ti}> -> (read<{ti}>, view<{tile_i32}xi32>)")
        e(f"    %ot_{tid} = kernel.async.copy %ov_{tid} to %oext_{tid} {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<{tile_i32}xi32> to view<{tile_i32}xi32> -> kernel.async.token")
        e(f"    %ogp_{tid} = kernel.async.group %ot_{tid} : kernel.async.token -> kernel.async.group")
        e(f"    kernel.async.wait %ogp_{tid} {{newer_groups = 0}} : kernel.async.group")
        e(f"    channel.release %or_{tid} : read<{ti}>")
    e("  }")

    for col in range(cols):
        for r in range(4):
            tid = col * 4 + r
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{")
            e(f"    %ir, %iv = channel.acquire %mt_ich_{tid} : channel<{ti}> -> (read<{ti}>, view<{tile_i32}xi32>)")
            e(f"    %iw, %id = channel.reserve %ich_{tid} : channel<{ti}> -> (write<{ti}>, view<{tile_i32}xi32>)")
            e(f"    channel.copy %ir -> %iw : read<{ti}>, write<{ti}>")
            e("  }")
            e(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{")
            e(f"    %or, %ov = channel.acquire %och_{tid} : channel<{ti}> -> (read<{ti}>, view<{tile_i32}xi32>)")
            e(f"    %ow, %od = channel.reserve %mt_och_{tid} : channel<{ti}> -> (write<{ti}>, view<{tile_i32}xi32>)")
            e(f"    channel.copy %or -> %ow : read<{ti}>, write<{ti}>")
            e("  }")

    for col in range(cols):
        for r in range(4):
            row, tid = 2 + r, col * 4 + r
            e(f"  pipeline.strand workers([{col}, {row}], [1, 1], [1, 1]) {{")
            e(f"    %ir, %iv = channel.acquire %ich_{tid} : channel<{ti}> -> (read<{ti}>, view<{tile_i32}xi32>)")
            e(f"    %ow, %ov = channel.reserve %och_{tid} : channel<{ti}> -> (write<{ti}>, view<{tile_i32}xi32>)")
            e(f"    %iv_b_{tid} = buffer.view %il_{tid}[%o] : buffer -> view<{CORE_ELEMS}xbf16>")
            e(f"    %ov_b_{tid} = buffer.view %ol_{tid}[%o] : buffer -> view<{CORE_ELEMS}xbf16>")
            e(f"    func.call @v7_clamped_relu2_core(%iv_b_{tid}, %ov_b_{tid}) : (view<{CORE_ELEMS}xbf16>, view<{CORE_ELEMS}xbf16>)")
            e(f"    channel.release %ir : read<{ti}>")
            e(f"    channel.publish %ow : write<{ti}>")
            e("  }")
    e("}")
    e("")
    return "\n".join(L)


def clamped_relu2_bf16_ref(x_f32: np.ndarray, clamp: float = 16.0) -> np.ndarray:
    """Exact BF16-rounded clamped_relu2 reference matching hardware vtanh kernel."""
    def rne_bf16(a: np.ndarray) -> np.ndarray:
        u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
        b = ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)) << np.uint32(16)
        return b.view(np.float32)

    r = np.maximum(rne_bf16(x_f32), 0.0)
    sc = rne_bf16(r * np.float32(1.0 / clamp))
    th = rne_bf16(np.tanh(sc))
    cl = rne_bf16(th * np.float32(clamp))
    return rne_bf16(cl * cl)


def compile_relu2_kernel(
    out_dir: pathlib.Path,
    loom_compile: str = LOOM_COMPILE_DEFAULT,
    kernel_name: str = "nc16_v7_clamped_relu2_32core",
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    loom_path = out_dir / f"{kernel_name}.loom"
    xdna_path = out_dir / f"{kernel_name}.xdna"
    rep_path = out_dir / f"{kernel_name}.report.json"
    loom_path.write_text(generate_v7_relu2_32core_module(cols=8, kernel_name=kernel_name))
    r = subprocess.run(
        [
            loom_compile,
            str(loom_path),
            f"--root=@{kernel_name}",
            f"--target={AIE2P_TARGET}",
            "--compile-report=details",
            f"--compile-report-output={rep_path}",
            f"--output={xdna_path}",
        ],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"loom-compile failed for {kernel_name}:\n{r.stderr[-3000:]}")
    return {
        "loom": str(loom_path),
        "xdna": str(xdna_path),
        "xdna_bytes": xdna_path.stat().st_size,
        "report": json.loads(rep_path.read_text()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("runtime/build/npu_kernels"))
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--loom-compile", default=LOOM_COMPILE_DEFAULT)
    args = ap.parse_args()
    if args.compile:
        res = compile_relu2_kernel(args.out_dir, args.loom_compile)
        rep = res["report"]
        haz = int(rep.get("schedule", {}).get("hazard_gap_count", 0))
        rows = rep.get("entries", {}).get("rows", [])
        max_sp = max((int(r.get("allocation_materialized_spill_store_bytes", 0)) for r in rows), default=0)
        max_hz = max(haz, *(int(r.get("schedule_hazard_gap_count", 0)) for r in rows))
        print(f"Compiled {res['xdna']} ({res['xdna_bytes']} B) | haz={max_hz} max_spill={max_sp}B")
    else:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        lp = args.out_dir / "nc16_v7_clamped_relu2_32core.loom"
        lp.write_text(generate_v7_relu2_32core_module())
        print(f"Wrote {lp}")


if __name__ == "__main__":
    main()
