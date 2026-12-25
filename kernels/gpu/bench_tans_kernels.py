"""Live gfx1151 (rdna://) hardware throughput benchmark for Day 1 T1.3 kernels.

Uses hrx-loom 0.3.0 `loom-benchmark --device=rdna --measure=dispatch_complete`
with realistic compressed tANS bit consumption (no L2-cached zero-stride shortcuts)
and an apples-to-apples raw BF16 GEMV baseline on the same GPU.
Checks for 0 other GPU processes before running.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
KERNELS_DIR = REPO_ROOT / "kernels" / "gpu"
LOOM_TOOLS = Path("/home/q/Development/Scratch/loom-0.3/build/loom/src/loom/tools")
LOOM_BENCH = LOOM_TOOLS / "loom-benchmark" / "loom-benchmark"


def check_no_other_gpu_procs() -> None:
    proc = subprocess.run(["ps", "aux"], capture_output=True, text=True, check=True)
    bad = []
    for line in proc.stdout.splitlines():
        if any(k in line for k in ("loom-serve", "loom-run", "loom-benchmark", "vllm", "llama-server")):
            if "bench_tans_kernels.py" not in line and "grep" not in line:
                bad.append(line)
    if bad:
        raise RuntimeError("Other GPU processes running! Aborting benchmark:\n" + "\n".join(bad))


def _build_raw_bf16_bench_loom(n: int = 12288, k: int = 3072) -> str:
    n_grp = (n + 63) // 64
    k8 = k // 8
    return f"""
amdgpu.target<gfx11-generic> @raw_w64 {{subgroup_size = 64}}
kernel.def target(@raw_w64) export("raw_bf16_gemv") @raw_bf16_gemv(%n_out: index) {{
  %c1 = index.constant 1 : index
  %c63 = index.constant 63 : index
  %c64 = index.constant 64 : index
  %np = index.add %n_out, %c63 : index
  %wg = index.div %np, %c64 : index
  kernel.launch.config workgroups(%wg, %c1, %c1) workgroup_size(%c64, %c1, %c1) : index
}} launch(%n_arg: index, %k_arg: index, %x_arg: buffer, %w_arg: buffer, %y_arg: buffer) {{
  %x_b, %w_b, %y_b = buffer.assume.noalias %x_arg, %w_arg, %y_arg : buffer, buffer, buffer
  %wg_x = kernel.workgroup.id<x> : index
  %tid_r = kernel.workitem.id<x> : index
  %tid = index.assume %tid_r [range(%tid_r, 0, 63)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c8 = index.constant 8 : index
  %c63 = index.constant 63 : index
  %c64 = index.constant 64 : index
  %o0 = index.constant 0 : offset
  %n_dim = index.assume %n_arg [range(%n_arg, 1, 262144)] : index
  %k_dim = index.assume %k_arg [range(%k_arg, 16, 32768)] : index
  %k8 = index.div %k_dim, %c8 : index
  %np63 = index.add %n_dim, %c63 : index
  %n_grp = index.div %np63, %c64 : index
  %row = index.madd %wg_x, %c64, %tid : index
  %ok = index.cmp ult, %row, %n_dim : index
  scf.if %ok {{
    %row_ok = index.assume %row [ge(%row, 0), lt(%row, %n_dim)] : index
    %grp = index.assume %wg_x [ge(%wg_x, 0), lt(%wg_x, %n_grp)] : index
    %xv = buffer.view %x_b[%o0] : buffer -> view<[%k8]x8xf32>
    %wv = buffer.view %w_b[%o0] : buffer -> view<[%n_grp]x[%k8]x64x8xbf16>
    %yv = buffer.view %y_b[%o0] : buffer -> view<[%n_dim]xf32>
    %z0 = scalar.constant 0.0 : f32
    %acc = scf.for %j = [%c0 to %k8 step %c2](%a = %z0 : f32) -> (f32) {{
      %j0 = index.assume %j [ge(%j, 0), lt(%j, %k8)] : index
      %j1_r = index.add %j0, %c1 : index
      %j1 = index.assume %j1_r [ge(%j1_r, 0), lt(%j1_r, %k8)] : index
      %x0 = vector.load %xv[%j0, %c0] : view<[%k8]x8xf32> -> vector<8xf32>
      %w0bf = vector.load %wv[%grp, %j0, %tid, %c0] : view<[%n_grp]x[%k8]x64x8xbf16> -> vector<8xbf16>
      %x1 = vector.load %xv[%j1, %c0] : view<[%k8]x8xf32> -> vector<8xf32>
      %w1bf = vector.load %wv[%grp, %j1, %tid, %c0] : view<[%n_grp]x[%k8]x64x8xbf16> -> vector<8xbf16>
      %w0 = vector.extf %w0bf : vector<8xbf16> to vector<8xf32>
      %a1 = vector.dotf<reassoc|contract> %w0, %x0, %a : vector<8xf32>, vector<8xf32>, f32
      %w1 = vector.extf %w1bf : vector<8xbf16> to vector<8xf32>
      %a2 = vector.dotf<reassoc|contract> %w1, %x1, %a1 : vector<8xf32>, vector<8xf32>, f32
      scf.yield %a2 : f32
    }}
    view.store %acc, %yv[%row_ok] : f32, view<[%n_dim]xf32>
  }}
  kernel.return
}}
check.case public @raw_bf16_case {{
  %n = check.literal value({n}) : index
  %k = check.literal value({k}) : index
  %x = check.generate.fill value(0.25) : tensor<{k}xf32>
  %w = check.generate.fill value(0.5) : tensor<{n_grp * k8 * 64 * 8}xbf16>
  %y = check.generate.fill value(0.0) : tensor<{n}xf32>
  kernel.launch @raw_bf16_gemv[%n](%n, %k, %x, %w, %y)
      : [index](index, index, tensor<{k}xf32>, tensor<{n_grp * k8 * 64 * 8}xbf16>, tensor<{n}xf32>)
  check.return
}}
check.benchmark<@raw_bf16_case> @bench_raw_bf16
"""


def _build_bf16_bench_loom(n: int = 12288, k: int = 3072, nb_bits: int = 3) -> str:
    src = (KERNELS_DIR / "nc16_tans_bf16.loom").read_text()
    words_per_row = (k * nb_bits + 31) // 32 + 2
    stream_len = n * words_per_row + 4
    n_grp = (n + 63) // 64
    k4 = k // 4
    lut_entry = (127 << 23) | (((1 << nb_bits) - 1) << 14) | (nb_bits << 10) | 0

    harness = f"""
kernel.def target(@nc16_bf16_w64) @bench_init_bf16_meta(%n_rows: index) {{
  %c1 = index.constant 1 : index
  %c255 = index.constant 255 : index
  %c256 = index.constant 256 : index
  %np = index.add %n_rows, %c255 : index
  %wg = index.div %np, %c256 : index
  kernel.launch.config workgroups(%wg, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%n_arg: index, %stride_arg: i32, %meta_arg: buffer) {{
  %wg_x = kernel.workgroup.id<x> : index
  %tid_r = kernel.workitem.id<x> : index
  %tid = index.assume %tid_r [range(%tid_r, 0, 255)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c256 = index.constant 256 : index
  %o0 = index.constant 0 : offset
  %row = index.madd %wg_x, %c256, %tid : index
  %ok = index.cmp ult, %row, %n_arg : index
  scf.if %ok {{
    %row_ok = index.assume %row [ge(%row, 0), lt(%row, %n_arg)] : index
    %mv = buffer.view %meta_arg[%o0] : buffer -> view<[%n_arg]x3xi32>
    %z = scalar.constant 0 : i32
    %r32 = index.cast %row_ok : index to i32
    %c64_i = scalar.constant 64 : i32
    %grp = scalar.divsi %r32, %c64_i : i32
    %lane = scalar.remsi %r32, %c64_i : i32
    %grp_stride = scalar.muli %stride_arg, %c64_i : i32
    %grp_base = scalar.muli %grp, %grp_stride : i32
    %off = scalar.addi %grp_base, %lane : i32
    view.store %z, %mv[%row_ok, %c0] : i32, view<[%n_arg]x3xi32>
    view.store %z, %mv[%row_ok, %c1] : i32, view<[%n_arg]x3xi32>
    view.store %off, %mv[%row_ok, %c2] : i32, view<[%n_arg]x3xi32>
  }}
  kernel.return
}}

check.case public @bf16_gemv_case {{
  %n = check.literal value({n}) : index
  %k = check.literal value({k}) : index
  %t = check.literal value(1) : index
  %slen = check.literal value({stream_len}) : index
  %stride = check.literal value({words_per_row}) : i32
  %add0 = check.literal value(0) : i32
  %x = check.generate.fill value(0.25) : tensor<{k}xf32>
  %lut = check.generate.fill value({lut_entry}) : tensor<1024xi32>
  %meta = check.generate.fill value(0) : tensor<{n}x3xi32>
  %stream = check.generate.fill value(0) : tensor<{stream_len}xi32>
  %sm = check.generate.fill value(0) : tensor<{n_grp * k4 * 64 * 4}xi8>
  %y = check.generate.fill value(0.0) : tensor<{n}xf32>
  kernel.launch @bench_init_bf16_meta[%n](%n, %stride, %meta) : [index](index, i32, tensor<{n}x3xi32>)
  kernel.launch @nc16_tans_bf16_gemv[%n, %t](%n, %k, %slen, %add0, %x, %lut, %meta, %stream, %sm, %y)
      : [index, index](index, index, index, i32, tensor<{k}xf32>, tensor<1024xi32>, tensor<{n}x3xi32>, tensor<{stream_len}xi32>, tensor<{n_grp * k4 * 64 * 4}xi8>, tensor<{n}xf32>)
  check.return
}}

check.benchmark<@bf16_gemv_case> @bench_bf16_gemv
"""
    return src + "\n" + harness


def _build_mxfp4_bench_loom(n_slots: int = 10, n_alive: int = 4096, nb_bits: int = 3) -> str:
    src = (KERNELS_DIR / "nc16_tans_mxfp4.loom").read_text()
    w1_words_per_row = (24 * (1 + 32 * nb_bits) + 31) // 32 + 2
    w1_meta_rows = n_slots * n_alive
    w1_stream_len = w1_meta_rows * w1_words_per_row + 4

    nb2 = (n_alive + 31) // 32
    w2_ksplit = 4
    bps = (nb2 + w2_ksplit - 1) // w2_ksplit
    w2_words_per_row = (bps * (1 + 32 * nb_bits) + 31) // 32 + 2
    w2_meta_rows = n_slots * w2_ksplit * 768
    w2_stream_len = w2_meta_rows * w2_words_per_row + 4

    lut_entry = (3 << 24) | (((1 << nb_bits) - 1) << 14) | (nb_bits << 10) | 0

    harness = f"""
kernel.def target(@nc16_mxfp4_w64) @bench_init_mx_meta(%n_rows: index) {{
  %c1 = index.constant 1 : index
  %c255 = index.constant 255 : index
  %c256 = index.constant 256 : index
  %np = index.add %n_rows, %c255 : index
  %wg = index.div %np, %c256 : index
  kernel.launch.config workgroups(%wg, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%n_arg: index, %stride_arg: i32, %meta_arg: buffer) {{
  %wg_x = kernel.workgroup.id<x> : index
  %tid_r = kernel.workitem.id<x> : index
  %tid = index.assume %tid_r [range(%tid_r, 0, 255)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c256 = index.constant 256 : index
  %o0 = index.constant 0 : offset
  %row = index.madd %wg_x, %c256, %tid : index
  %ok = index.cmp ult, %row, %n_arg : index
  scf.if %ok {{
    %row_ok = index.assume %row [ge(%row, 0), lt(%row, %n_arg)] : index
    %mv = buffer.view %meta_arg[%o0] : buffer -> view<[%n_arg]x3xi32>
    %z = scalar.constant 0 : i32
    %r32 = index.cast %row_ok : index to i32
    %c64_i = scalar.constant 64 : i32
    %grp = scalar.divsi %r32, %c64_i : i32
    %lane = scalar.remsi %r32, %c64_i : i32
    %grp_stride = scalar.muli %stride_arg, %c64_i : i32
    %grp_base = scalar.muli %grp, %grp_stride : i32
    %off = scalar.addi %grp_base, %lane : i32
    view.store %z, %mv[%row_ok, %c0] : i32, view<[%n_arg]x3xi32>
    view.store %z, %mv[%row_ok, %c1] : i32, view<[%n_arg]x3xi32>
    view.store %off, %mv[%row_ok, %c2] : i32, view<[%n_arg]x3xi32>
  }}
  kernel.return
}}

kernel.def target(@nc16_mxfp4_w64) @bench_init_desc(%n_exp: index) {{
  %c1 = index.constant 1 : index
  %c64 = index.constant 64 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c64, %c1, %c1) : index
}} launch(%n_exp_arg: index, %na_i32: i32, %ids_arg: buffer, %desc_arg: buffer) {{
  %tid_r = kernel.workitem.id<x> : index
  %tid = index.assume %tid_r [range(%tid_r, 0, 63)] : index
  %ok = index.cmp ult, %tid, %n_exp_arg : index
  scf.if %ok {{
    %e = index.assume %tid [ge(%tid, 0), lt(%tid, %n_exp_arg)] : index
    %o0 = index.constant 0 : offset
    %c0 = index.constant 0 : index
    %c1 = index.constant 1 : index
    %c2 = index.constant 2 : index
    %c3 = index.constant 3 : index
    %c4 = index.constant 4 : index
    %c5 = index.constant 5 : index
    %c6 = index.constant 6 : index
    %c7 = index.constant 7 : index
    %iv = buffer.view %ids_arg[%o0] : buffer -> view<[%n_exp_arg]xi32>
    %dv = buffer.view %desc_arg[%o0] : buffer -> view<[%n_exp_arg]x8xi32>
    %e32 = index.cast %e : index to i32
    view.store %e32, %iv[%e] : i32, view<[%n_exp_arg]xi32>
    %z = scalar.constant 0 : i32
    %b120 = scalar.constant 120 : i32
    %c3072 = scalar.constant 3072 : i32
    %m1_off = scalar.muli %e32, %na_i32 : i32
    %m2_off = scalar.muli %e32, %c3072 : i32
    view.store %na_i32, %dv[%e, %c0] : i32, view<[%n_exp_arg]x8xi32>
    view.store %m1_off, %dv[%e, %c1] : i32, view<[%n_exp_arg]x8xi32>
    view.store %z, %dv[%e, %c2] : i32, view<[%n_exp_arg]x8xi32>
    view.store %b120, %dv[%e, %c3] : i32, view<[%n_exp_arg]x8xi32>
    view.store %m2_off, %dv[%e, %c4] : i32, view<[%n_exp_arg]x8xi32>
    view.store %z, %dv[%e, %c5] : i32, view<[%n_exp_arg]x8xi32>
    view.store %b120, %dv[%e, %c6] : i32, view<[%n_exp_arg]x8xi32>
    view.store %z, %dv[%e, %c7] : i32, view<[%n_exp_arg]x8xi32>
  }}
  kernel.return
}}

check.case public @mxfp4_w1_case {{
  %ns = check.literal value({n_slots}) : index
  %nt = check.literal value(1) : index
  %mr = check.literal value({w1_meta_rows}) : index
  %sl = check.literal value({w1_stream_len}) : index
  %na = check.literal value({n_alive}) : i32
  %st = check.literal value({w1_words_per_row}) : i32
  %x = check.generate.fill value(0.25) : tensor<768xf32>
  %ids = check.generate.fill value(0) : tensor<{n_slots}xi32>
  %desc = check.generate.fill value(0) : tensor<{n_slots}x8xi32>
  %lut = check.generate.fill value({lut_entry}) : tensor<1024xi32>
  %meta = check.generate.fill value(0) : tensor<{w1_meta_rows}x3xi32>
  %stream = check.generate.fill value(0) : tensor<{w1_stream_len}xi32>
  %h = check.generate.fill value(0.0) : tensor<{n_slots * 4096}xf32>
  kernel.launch @bench_init_desc[%ns](%ns, %na, %ids, %desc) : [index](index, i32, tensor<{n_slots}xi32>, tensor<{n_slots}x8xi32>)
  kernel.launch @bench_init_mx_meta[%mr](%mr, %st, %meta) : [index](index, i32, tensor<{w1_meta_rows}x3xi32>)
  kernel.launch @nc16_tans_mxfp4_w1_act[%ns, %nt](%ns, %mr, %sl, %x, %ids, %desc, %lut, %meta, %stream, %h)
      : [index, index](index, index, index, tensor<768xf32>, tensor<{n_slots}xi32>, tensor<{n_slots}x8xi32>, tensor<1024xi32>, tensor<{w1_meta_rows}x3xi32>, tensor<{w1_stream_len}xi32>, tensor<{n_slots * 4096}xf32>)
  check.return
}}

check.case public @mxfp4_w2_case {{
  %ns = check.literal value({n_slots}) : index
  %nt = check.literal value(1) : index
  %mr = check.literal value({w2_meta_rows}) : index
  %sl = check.literal value({w2_stream_len}) : index
  %na = check.literal value({n_alive}) : i32
  %st = check.literal value({w2_words_per_row}) : i32
  %h = check.generate.fill value(0.25) : tensor<{n_slots * 4096}xf32>
  %ids = check.generate.fill value(0) : tensor<{n_slots}xi32>
  %tw = check.generate.fill value(0.1) : tensor<{n_slots}xf32>
  %desc = check.generate.fill value(0) : tensor<{n_slots}x8xi32>
  %lut = check.generate.fill value({lut_entry}) : tensor<1024xi32>
  %meta = check.generate.fill value(0) : tensor<{w2_meta_rows}x3xi32>
  %stream = check.generate.fill value(0) : tensor<{w2_stream_len}xi32>
  %out = check.generate.fill value(0.0) : tensor<{n_slots * 4 * 768}xf32>
  kernel.launch @bench_init_desc[%ns](%ns, %na, %ids, %desc) : [index](index, i32, tensor<{n_slots}xi32>, tensor<{n_slots}x8xi32>)
  kernel.launch @bench_init_mx_meta[%mr](%mr, %st, %meta) : [index](index, i32, tensor<{w2_meta_rows}x3xi32>)
  kernel.launch @nc16_tans_mxfp4_w2_slot[%ns, %nt](%ns, %mr, %sl, %h, %ids, %tw, %desc, %lut, %meta, %stream, %out)
      : [index, index](index, index, index, tensor<{n_slots * 4096}xf32>, tensor<{n_slots}xi32>, tensor<{n_slots}xf32>, tensor<{n_slots}x8xi32>, tensor<1024xi32>, tensor<{w2_meta_rows}x3xi32>, tensor<{w2_stream_len}xi32>, tensor<{n_slots * 4 * 768}xf32>)
  check.return
}}

check.benchmark<@mxfp4_w1_case> @bench_mxfp4_w1
check.benchmark<@mxfp4_w2_case> @bench_mxfp4_w2
"""
    return src + "\n" + harness


def _build_zskip_bench_looms(nb_bits: int = 3) -> tuple[str, str]:
    """Build exact ReLU^2 zero-skip benchmarks:
      1) MXFP4 w2_zskip (10x768x4096, 84% zero sparsity: 5/32 nonzero cols per block)
      2) BF16  w2_zskip (3072x12288, 80% zero sparsity: 1/5 nonzero cols)
    """
    mx_src = (KERNELS_DIR / "nc16_tans_mxfp4.loom").read_text()
    n_slots = 10
    n_blocks_exp = 128
    total_blocks = n_slots * n_blocks_exp
    total_cols = n_slots * 4096
    words_per_col_lane = (20 + 12 * nb_bits + 31) // 32 + 2  # +2 sentinel rows
    col_words = words_per_col_lane * 64
    stream_len = total_cols * col_words + 64
    lut_mx = (3 << 24) | (((1 << nb_bits) - 1) << 14) | (nb_bits << 10) | 0

    mx_harness = f"""
kernel.def target(@nc16_mxfp4_w64) @init_zskip_mx(%n_cols: index) {{
  %c1 = index.constant 1 : index
  %c255 = index.constant 255 : index
  %c256 = index.constant 256 : index
  %np = index.add %n_cols, %c255 : index
  %wg = index.div %np, %c256 : index
  kernel.launch.config workgroups(%wg, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%n_cols_arg: index, %h_arg: buffer, %ids_arg: buffer, %desc_arg: buffer, %coff_arg: buffer) {{
  %wg_x = kernel.workgroup.id<x> : index
  %tid_r = kernel.workitem.id<x> : index
  %tid = index.assume %tid_r [range(%tid_r, 0, 255)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c4 = index.constant 4 : index
  %c5 = index.constant 5 : index
  %c6 = index.constant 6 : index
  %c10 = index.constant 10 : index
  %c256 = index.constant 256 : index
  %o0 = index.constant 0 : offset
  %col = index.madd %wg_x, %c256, %tid : index
  %ok = index.cmp ult, %col, %n_cols_arg : index
  scf.if %ok {{
    %col_ok = index.assume %col [ge(%col, 0), lt(%col, %n_cols_arg)] : index
    %hv = buffer.view %h_arg[%o0] : buffer -> view<[%n_cols_arg]xf32>
    %cv = buffer.view %coff_arg[%o0] : buffer -> view<[%n_cols_arg]xi32>
    %c32_i = scalar.constant 32 : i32
    %c5_i = scalar.constant 5 : i32
    %col_i = index.cast %col_ok : index to i32
    %in_blk = scalar.remsi %col_i, %c32_i : i32
    %is_nz = scalar.cmpi slt, %in_blk, %c5_i : i32
    %f0 = scalar.constant 0.0 : f32
    %f1 = scalar.constant 0.25 : f32
    %hv_val = scf.select %is_nz, %f1, %f0 : f32
    view.store %hv_val, %hv[%col_ok] : f32, view<[%n_cols_arg]xf32>
    %c_cw = scalar.constant {col_words} : i32
    %off = scalar.muli %col_i, %c_cw : i32
    view.store %off, %cv[%col_ok] : i32, view<[%n_cols_arg]xi32>
  }}
  %is_e = index.cmp ult, %col, %c10 : index
  scf.if %is_e {{
    %e = index.assume %col [range(%col, 0, 9)] : index
    %iv = buffer.view %ids_arg[%o0] : buffer -> view<10xi32>
    %dv = buffer.view %desc_arg[%o0] : buffer -> view<10x8xi32>
    %e32 = index.cast %e : index to i32
    view.store %e32, %iv[%e] : i32, view<10xi32>
    %c4096_i = scalar.constant 4096 : i32
    %c128_i = scalar.constant 128 : i32
    %z = scalar.constant 0 : i32
    %cb = scalar.muli %e32, %c4096_i : i32
    %sb = scalar.muli %e32, %c128_i : i32
    view.store %c4096_i, %dv[%e, %c0] : i32, view<10x8xi32>
    view.store %cb, %dv[%e, %c4] : i32, view<10x8xi32>
    view.store %z, %dv[%e, %c5] : i32, view<10x8xi32>
    view.store %sb, %dv[%e, %c6] : i32, view<10x8xi32>
  }}
  kernel.return
}}

check.case public @mxfp4_w2_zskip_case {{
  %ns = check.literal value({n_slots}) : index
  %nt = check.literal value(1) : index
  %tb = check.literal value({total_blocks}) : index
  %tc = check.literal value({total_cols}) : index
  %sl = check.literal value({stream_len}) : index
  %ns32 = check.literal value({n_slots * 32}) : index
  %h = check.generate.fill value(0.0) : tensor<{total_cols}xf32>
  %ids = check.generate.fill value(0) : tensor<{n_slots}xi32>
  %tw = check.generate.fill value(0.1) : tensor<{n_slots}xf32>
  %desc = check.generate.fill value(0) : tensor<{n_slots}x8xi32>
  %lut = check.generate.fill value({lut_mx}) : tensor<1024xi32>
  %sc = check.generate.fill value(120) : tensor<{total_blocks * 768}xi8>
  %coff = check.generate.fill value(0) : tensor<{total_cols}xi32>
  %stream = check.generate.fill value(0) : tensor<{stream_len}xi32>
  %sout = check.generate.fill value(0.0) : tensor<{n_slots * 32 * 768}xf32>
  %lout = check.generate.fill value(0.0) : tensor<768xf32>
  kernel.launch @init_zskip_mx[%tc](%tc, %h, %ids, %desc, %coff)
      : [index](index, tensor<{total_cols}xf32>, tensor<{n_slots}xi32>, tensor<{n_slots}x8xi32>, tensor<{total_cols}xi32>)
  kernel.launch @nc16_tans_mxfp4_w2_zskip[%ns, %nt](%ns, %tb, %tc, %sl, %h, %ids, %tw, %desc, %lut, %sc, %coff, %stream, %sout)
      : [index, index](index, index, index, index, tensor<{total_cols}xf32>, tensor<{n_slots}xi32>, tensor<{n_slots}xf32>, tensor<{n_slots}x8xi32>, tensor<1024xi32>, tensor<{total_blocks * 768}xi8>, tensor<{total_cols}xi32>, tensor<{stream_len}xi32>, tensor<{n_slots * 32 * 768}xf32>)
  kernel.launch @nc16_tans_mxfp4_w2_combine[%nt](%ns32, %sout, %lout)
      : [index](index, tensor<{n_slots * 32 * 768}xf32>, tensor<768xf32>)
  check.return
}}
check.benchmark<@mxfp4_w2_zskip_case> @bench_mxfp4_w2_zskip
"""

    bf_src = (KERNELS_DIR / "nc16_tans_bf16.loom").read_text()
    n_bf, k_bf = 3072, 12288
    n_tiles = n_bf // 768  # 4
    k_split = 32
    bf_stream_len = k_bf * n_tiles * col_words + 64
    lut_bf = (127 << 23) | (((1 << nb_bits) - 1) << 14) | (nb_bits << 10) | 0

    bf_harness = f"""
kernel.def target(@nc16_bf16_w64) @init_zskip_bf(%k_dim: index) {{
  %c1 = index.constant 1 : index
  %c255 = index.constant 255 : index
  %c256 = index.constant 256 : index
  %np = index.add %k_dim, %c255 : index
  %wg = index.div %np, %c256 : index
  kernel.launch.config workgroups(%wg, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%k_arg: index, %x_arg: buffer, %coff_arg: buffer) {{
  %wg_x = kernel.workgroup.id<x> : index
  %tid_r = kernel.workitem.id<x> : index
  %tid = index.assume %tid_r [range(%tid_r, 0, 255)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c3 = index.constant 3 : index
  %c256 = index.constant 256 : index
  %o0 = index.constant 0 : offset
  %col = index.madd %wg_x, %c256, %tid : index
  %ok = index.cmp ult, %col, %k_arg : index
  scf.if %ok {{
    %col_ok = index.assume %col [ge(%col, 0), lt(%col, %k_arg)] : index
    %xv = buffer.view %x_arg[%o0] : buffer -> view<[%k_arg]xf32>
    %cv = buffer.view %coff_arg[%o0] : buffer -> view<[%k_arg]x4xi32>
    %c5_i = scalar.constant 5 : i32
    %z_i = scalar.constant 0 : i32
    %col_i = index.cast %col_ok : index to i32
    %rem5 = scalar.remsi %col_i, %c5_i : i32
    %is_nz = scalar.cmpi eq, %rem5, %z_i : i32
    %f0 = scalar.constant 0.0 : f32
    %f1 = scalar.constant 0.25 : f32
    %xv_val = scf.select %is_nz, %f1, %f0 : f32
    view.store %xv_val, %xv[%col_ok] : f32, view<[%k_arg]xf32>
    %c_cw = scalar.constant {col_words} : i32
    %c4_i = scalar.constant 4 : i32
    %base = scalar.muli %col_i, %c4_i : i32
    %o_0 = scalar.muli %base, %c_cw : i32
    %o_1 = scalar.addi %o_0, %c_cw : i32
    %o_2 = scalar.addi %o_1, %c_cw : i32
    %o_3 = scalar.addi %o_2, %c_cw : i32
    view.store %o_0, %cv[%col_ok, %c0] : i32, view<[%k_arg]x4xi32>
    view.store %o_1, %cv[%col_ok, %c1] : i32, view<[%k_arg]x4xi32>
    view.store %o_2, %cv[%col_ok, %c2] : i32, view<[%k_arg]x4xi32>
    view.store %o_3, %cv[%col_ok, %c3] : i32, view<[%k_arg]x4xi32>
  }}
  kernel.return
}}

check.case public @bf16_w2_zskip_case {{
  %nt = check.literal value({n_tiles}) : index
  %ks = check.literal value({k_split}) : index
  %t1 = check.literal value(1) : index
  %nb = check.literal value({n_bf}) : index
  %kb = check.literal value({k_bf}) : index
  %sl = check.literal value({bf_stream_len}) : index
  %add0 = check.literal value(0) : i32
  %x = check.generate.fill value(0.0) : tensor<{k_bf}xf32>
  %lut = check.generate.fill value({lut_bf}) : tensor<1024xi32>
  %coff = check.generate.fill value(0) : tensor<{k_bf * n_tiles}xi32>
  %stream = check.generate.fill value(0) : tensor<{bf_stream_len}xi32>
  %sm = check.generate.fill value(0) : tensor<{k_bf * n_tiles * 64 * 3}xi32>
  %part = check.generate.fill value(0.0) : tensor<{k_split * n_bf}xf32>
  %y = check.generate.fill value(0.0) : tensor<{n_bf}xf32>
  kernel.launch @init_zskip_bf[%kb](%kb, %x, %coff) : [index](index, tensor<{k_bf}xf32>, tensor<{k_bf * n_tiles}xi32>)
  kernel.launch @nc16_tans_bf16_w2_zskip[%nt, %ks, %t1](%kb, %sl, %x, %lut, %coff, %stream, %sm, %part)
      : [index, index, index](index, index, tensor<{k_bf}xf32>, tensor<1024xi32>, tensor<{k_bf * n_tiles}xi32>, tensor<{bf_stream_len}xi32>, tensor<{k_bf * n_tiles * 64 * 3}xi32>, tensor<{k_split * n_bf}xf32>)
  kernel.launch @nc16_tans_bf16_w2_zskip_combine[%nb, %t1](%nb, %ks, %add0, %part, %y)
      : [index, index](index, index, i32, tensor<{k_split * n_bf}xf32>, tensor<{n_bf}xf32>)
  check.return
}}
check.benchmark<@bf16_w2_zskip_case> @bench_bf16_w2_zskip
"""
    return mx_src + "\n" + mx_harness, bf_src + "\n" + bf_harness


def _build_raw_zskip_bench_loom() -> str:
    """Raw K-major MXFP4 w2_zskip bench (v3 W2_RAW_KM): 10x768x4096, 84% zeros.

    Same sparsity pattern as the tANS zskip bench (5/32 nonzero cols per block)
    so latencies are directly comparable against the 27.3 us tANS baseline.
    """
    src = (KERNELS_DIR / "nc16_tans_mxfp4.loom").read_text()
    n_slots = 10
    total_blocks = n_slots * 128
    total_cols = n_slots * 4096
    total_raw = total_cols * 384  # raw nibble bytes (all cols alive in bench)

    harness = f"""
kernel.def target(@nc16_mxfp4_w64) @init_raw_zskip_mx(%n_cols: index) {{
  %c1 = index.constant 1 : index
  %c255 = index.constant 255 : index
  %c256 = index.constant 256 : index
  %np = index.add %n_cols, %c255 : index
  %wg = index.div %np, %c256 : index
  kernel.launch.config workgroups(%wg, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%n_cols_arg: index, %h_arg: buffer, %ids_arg: buffer, %desc_arg: buffer, %rank_arg: buffer) {{
  %wg_x = kernel.workgroup.id<x> : index
  %tid_r = kernel.workitem.id<x> : index
  %tid = index.assume %tid_r [range(%tid_r, 0, 255)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c4 = index.constant 4 : index
  %c5 = index.constant 5 : index
  %c6 = index.constant 6 : index
  %c10 = index.constant 10 : index
  %c256 = index.constant 256 : index
  %o0 = index.constant 0 : offset
  %col = index.madd %wg_x, %c256, %tid : index
  %ok = index.cmp ult, %col, %n_cols_arg : index
  scf.if %ok {{
    %col_ok = index.assume %col [ge(%col, 0), lt(%col, %n_cols_arg)] : index
    %hv = buffer.view %h_arg[%o0] : buffer -> view<[%n_cols_arg]xf32>
    %rv = buffer.view %rank_arg[%o0] : buffer -> view<[%n_cols_arg]xi16>
    %c32_i = scalar.constant 32 : i32
    %c5_i = scalar.constant 5 : i32
    %c4096_i = scalar.constant 4096 : i32
    %col_i = index.cast %col_ok : index to i32
    %in_blk = scalar.remsi %col_i, %c32_i : i32
    %is_nz = scalar.cmpi slt, %in_blk, %c5_i : i32
    %f0 = scalar.constant 0.0 : f32
    %f1 = scalar.constant 0.25 : f32
    %hv_val = scf.select %is_nz, %f1, %f0 : f32
    view.store %hv_val, %hv[%col_ok] : f32, view<[%n_cols_arg]xf32>
    %local = scalar.remsi %col_i, %c4096_i : i32
    %local16 = scalar.trunci %local : i32 to i16
    view.store %local16, %rv[%col_ok] : i16, view<[%n_cols_arg]xi16>
  }}
  %is_e = index.cmp ult, %col, %c10 : index
  scf.if %is_e {{
    %e = index.assume %col [range(%col, 0, 9)] : index
    %iv = buffer.view %ids_arg[%o0] : buffer -> view<10xi32>
    %dv = buffer.view %desc_arg[%o0] : buffer -> view<10x8xi32>
    %e32 = index.cast %e : index to i32
    view.store %e32, %iv[%e] : i32, view<10xi32>
    %c4096_i = scalar.constant 4096 : i32
    %c128_i = scalar.constant 128 : i32
    %craw = scalar.constant {4096 * 384} : i32
    %z = scalar.constant 0 : i32
    %cb = scalar.muli %e32, %c4096_i : i32
    %rb = scalar.muli %e32, %craw : i32
    %sb = scalar.muli %e32, %c128_i : i32
    view.store %c4096_i, %dv[%e, %c0] : i32, view<10x8xi32>
    view.store %cb, %dv[%e, %c4] : i32, view<10x8xi32>
    view.store %rb, %dv[%e, %c5] : i32, view<10x8xi32>
    view.store %sb, %dv[%e, %c6] : i32, view<10x8xi32>
  }}
  kernel.return
}}

check.case public @mxfp4_w2_raw_zskip_case {{
  %ns = check.literal value({n_slots}) : index
  %nt = check.literal value(1) : index
  %tb = check.literal value({total_blocks}) : index
  %tc = check.literal value({total_cols}) : index
  %rl = check.literal value({total_raw}) : index
  %ns32 = check.literal value({n_slots * 32}) : index
  %h = check.generate.fill value(0.0) : tensor<{total_cols}xf32>
  %ids = check.generate.fill value(0) : tensor<{n_slots}xi32>
  %tw = check.generate.fill value(0.1) : tensor<{n_slots}xf32>
  %desc = check.generate.fill value(0) : tensor<{n_slots}x8xi32>
  %kval = check.generate.fill value(3) : tensor<16xi32>
  %sc = check.generate.fill value(120) : tensor<{total_blocks * 768}xi8>
  %rank = check.generate.fill value(0) : tensor<{total_cols}xi16>
  %raw = check.generate.fill value(0) : tensor<{total_raw}xi8>
  %sout = check.generate.fill value(0.0) : tensor<{n_slots * 32 * 768}xf32>
  %lout = check.generate.fill value(0.0) : tensor<768xf32>
  kernel.launch @init_raw_zskip_mx[%tc](%tc, %h, %ids, %desc, %rank)
      : [index](index, tensor<{total_cols}xf32>, tensor<{n_slots}xi32>, tensor<{n_slots}x8xi32>, tensor<{total_cols}xi16>)
  kernel.launch @nc16_tans_mxfp4_w2_raw_zskip[%ns, %nt](%ns, %tb, %tc, %rl, %h, %ids, %tw, %desc, %kval, %sc, %rank, %raw, %sout)
      : [index, index](index, index, index, index, tensor<{total_cols}xf32>, tensor<{n_slots}xi32>, tensor<{n_slots}xf32>, tensor<{n_slots}x8xi32>, tensor<16xi32>, tensor<{total_blocks * 768}xi8>, tensor<{total_cols}xi16>, tensor<{total_raw}xi8>, tensor<{n_slots * 32 * 768}xf32>)
  kernel.launch @nc16_tans_mxfp4_w2_combine[%nt](%ns32, %sout, %lout)
      : [index](index, tensor<{n_slots * 32 * 768}xf32>, tensor<768xf32>)
  check.return
}}
check.benchmark<@mxfp4_w2_raw_zskip_case> @bench_mxfp4_w2_raw_zskip
"""
    return src + "\n" + harness


def _build_abliterate_bench_loom() -> str:
    src = (KERNELS_DIR / "nc16_abliterate.loom").read_text()
    harness = """
check.case public @ablit_case {
  %ns = check.literal value(3) : index
  %nt = check.literal value(1) : index
  %dim = check.literal value(3072) : index
  %rank = check.literal value(4) : index
  %en = check.literal value(1) : i32
  %np = check.literal value(1) : i32
  %alpha = check.literal value(1.0) : f32
  %tau = check.literal value(0.1) : f32
  %h = check.generate.fill value(0.5) : tensor<9216xf32>
  %r = check.generate.fill value(0.01) : tensor<36864xbf16>
  kernel.launch @nc16_abliterate[%ns, %nt](%dim, %rank, %en, %np, %alpha, %tau, %h, %r)
      : [index, index](index, index, i32, i32, f32, f32, tensor<9216xf32>, tensor<36864xbf16>)
  check.return
}

check.benchmark<@ablit_case> @bench_abliterate
"""
    return src + "\n" + harness


def _run_bench(loom_text: str, bench_sym: str, batch_size: int = 32, max_batches: int = 30) -> tuple[float, float]:
    """Run dispatch_complete benchmark and return (p50_us, min_us) per logical op."""
    with tempfile.TemporaryDirectory(prefix="nc16_bench_") as tmp:
        loom_path = Path(tmp) / "bench.loom"
        out_json = Path(tmp) / "res.json"
        loom_path.write_text(loom_text)
        proc = subprocess.run(
            [
                str(LOOM_BENCH),
                str(loom_path),
                "--device=rdna",
                f"--benchmark={bench_sym}",
                "--measure=dispatch_complete",
                f"--batch-size={batch_size}",
                f"--max-batches={max_batches}",
                f"--output={out_json}",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"loom-benchmark failed for {bench_sym}:\n{proc.stderr}\n{proc.stdout}")
        data = json.loads(out_json.read_text())
        op_t = data["work_items"][0]["measurement"]["operation_timing_ns"]
        return float(op_t["p50"]) / 1e3, float(op_t["min"]) / 1e3


def main() -> int:
    check_no_other_gpu_procs()

    n, k = 12288, 3072
    raw_bf16_bytes = n * k * 2
    comp_bf16_bytes = n * k * 1 + n * ((k * 3 + 31) // 32 + 2) * 4

    # 0. Baseline raw BF16 GEMV (same shape & wave64 layout)
    raw_p50, raw_min = _run_bench(_build_raw_bf16_bench_loom(n, k), "@bench_raw_bf16")
    print(
        f"raw_bf16_gemv_baseline  ({n}x{k}): p50={raw_p50:7.1f} us (min={raw_min:6.1f} us) | "
        f"p50={raw_bf16_bytes / 1e3 / raw_p50:6.1f} GB/s (peak={raw_bf16_bytes / 1e3 / raw_min:6.1f} GB/s)"
    )

    # 1. Fused Wave64 tANS + BF16 GEMV
    bf16_p50, bf16_min = _run_bench(_build_bf16_bench_loom(n, k, nb_bits=3), "@bench_bf16_gemv")
    print(
        f"nc16_tans_bf16_gemv     ({n}x{k}): p50={bf16_p50:7.1f} us (min={bf16_min:6.1f} us) | "
        f"eff_p50={raw_bf16_bytes / 1e3 / bf16_p50:6.1f} GB/s (peak={raw_bf16_bytes / 1e3 / bf16_min:6.1f} GB/s) | "
        f"phys_p50={comp_bf16_bytes / 1e3 / bf16_p50:6.1f} GB/s"
    )

    # 2. MXFP4 w1_act (10 experts x 4096 x 768)
    raw_mx_bytes = 10 * 4096 * 24 * 17
    comp_w1_bytes = 10 * 4096 * ((24 * (1 + 32 * 3) + 31) // 32 + 2) * 4
    mx_loom = _build_mxfp4_bench_loom(10, 4096, nb_bits=3)
    w1_p50, w1_min = _run_bench(mx_loom, "@bench_mxfp4_w1")
    print(
        f"nc16_tans_mxfp4_w1_act  (10x4096x768): p50={w1_p50:7.1f} us (min={w1_min:6.1f} us) | "
        f"eff_p50={raw_mx_bytes / 1e3 / w1_p50:6.1f} GB/s (peak={raw_mx_bytes / 1e3 / w1_min:6.1f} GB/s) | "
        f"phys_p50={comp_w1_bytes / 1e3 / w1_p50:6.1f} GB/s"
    )

    # 3. MXFP4 w2_slot (10 experts x 768 x 4096)
    comp_w2_bytes = 10 * 768 * ((128 * (1 + 32 * 3) + 31) // 32 + 2) * 4
    w2_p50, w2_min = _run_bench(mx_loom, "@bench_mxfp4_w2")
    print(
        f"nc16_tans_mxfp4_w2_slot (10x768x4096): p50={w2_p50:7.1f} us (min={w2_min:6.1f} us) | "
        f"eff_p50={raw_mx_bytes / 1e3 / w2_p50:6.1f} GB/s (peak={raw_mx_bytes / 1e3 / w2_min:6.1f} GB/s) | "
        f"phys_p50={comp_w2_bytes / 1e3 / w2_p50:6.1f} GB/s"
    )

    # 4. Exact ReLU^2 zero-skip K-major w2 benchmarks (84% MXFP4, 80% BF16)
    mx_zs_loom, bf_zs_loom = _build_zskip_bench_looms(nb_bits=3)
    mx_zs_p50, mx_zs_min = _run_bench(mx_zs_loom, "@bench_mxfp4_w2_zskip")
    print(
        f"nc16_tans_mxfp4_w2_zskip(10x768x4096 84%z): p50={mx_zs_p50:7.1f} us (min={mx_zs_min:6.1f} us) | "
        f"eff_p50={raw_mx_bytes / 1e3 / mx_zs_p50:6.1f} GB/s (peak={raw_mx_bytes / 1e3 / mx_zs_min:6.1f} GB/s)"
    )
    # 4b. v3 RAW K-major w2_zskip (same sparsity pattern -> directly comparable)
    raw_zs_loom = _build_raw_zskip_bench_loom()
    raw_zs_p50, raw_zs_min = _run_bench(raw_zs_loom, "@bench_mxfp4_w2_raw_zskip")
    raw_zs_phys_bytes = 10 * 4096 * (5 / 32) * (384 + 24)  # nonzero cols x (nibbles + amortized scales)
    print(
        f"nc16_tans_mxfp4_w2_raw_zskip(10x768x4096 84%z): p50={raw_zs_p50:7.1f} us (min={raw_zs_min:6.1f} us) | "
        f"eff_p50={raw_mx_bytes / 1e3 / raw_zs_p50:6.1f} GB/s (peak={raw_mx_bytes / 1e3 / raw_zs_min:6.1f} GB/s) | "
        f"phys_p50={raw_zs_phys_bytes / 1e3 / raw_zs_p50:6.1f} GB/s"
    )
    bf_zs_p50, bf_zs_min = _run_bench(bf_zs_loom, "@bench_bf16_w2_zskip")
    print(
        f"nc16_tans_bf16_w2_zskip (3072x12288  80%z): p50={bf_zs_p50:7.1f} us (min={bf_zs_min:6.1f} us) | "
        f"eff_p50={raw_bf16_bytes / 1e3 / bf_zs_p50:6.1f} GB/s (peak={raw_bf16_bytes / 1e3 / bf_zs_min:6.1f} GB/s)"
    )

    # 5. Abliteration hook
    ab_p50, ab_min = _run_bench(_build_abliterate_bench_loom(), "@bench_abliterate", batch_size=64, max_batches=25)
    print(f"nc16_abliterate         (3x3072 r=4):  p50={ab_p50:7.1f} us (min={ab_min:6.1f} us)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
