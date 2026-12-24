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
    k4 = k // 4
    return f"""
amdgpu.target<gfx11-generic> @raw_w64 {{subgroup_size = 64}}
kernel.def target(@raw_w64) export("raw_bf16_gemv") @raw_bf16_gemv(%n_out: index) {{
  %c1 = index.constant 1 : index
  %c127 = index.constant 127 : index
  %c128 = index.constant 128 : index
  %np = index.add %n_out, %c127 : index
  %wg = index.div %np, %c128 : index
  kernel.launch.config workgroups(%wg, %c1, %c1) workgroup_size(%c128, %c1, %c1) : index
}} launch(%n_arg: index, %k_arg: index, %x_arg: buffer, %w_arg: buffer, %y_arg: buffer) {{
  %x_b, %w_b, %y_b = buffer.assume.noalias %x_arg, %w_arg, %y_arg : buffer, buffer, buffer
  %wg_x = kernel.workgroup.id<x> : index
  %tid_r = kernel.workitem.id<x> : index
  %tid = index.assume %tid_r [range(%tid_r, 0, 127)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c4 = index.constant 4 : index
  %c63 = index.constant 63 : index
  %c64 = index.constant 64 : index
  %c128 = index.constant 128 : index
  %o0 = index.constant 0 : offset
  %n_dim = index.assume %n_arg [range(%n_arg, 1, 262144)] : index
  %k_dim = index.assume %k_arg [range(%k_arg, 4, 32768)] : index
  %k4 = index.div %k_dim, %c4 : index
  %np63 = index.add %n_dim, %c63 : index
  %n_grp = index.div %np63, %c64 : index
  %row = index.madd %wg_x, %c128, %tid : index
  %ok = index.cmp ult, %row, %n_dim : index
  scf.if %ok {{
    %row_ok = index.assume %row [ge(%row, 0), lt(%row, %n_dim)] : index
    %grp_r = index.div %row_ok, %c64 : index
    %grp = index.assume %grp_r [ge(%grp_r, 0), lt(%grp_r, %n_grp)] : index
    %lane_r = index.rem %row_ok, %c64 : index
    %lane = index.assume %lane_r [range(%lane_r, 0, 63)] : index
    %xv = buffer.view %x_b[%o0] : buffer -> view<[%k4]x4xf32>
    %wv = buffer.view %w_b[%o0] : buffer -> view<[%n_grp]x[%k4]x64x4xbf16>
    %yv = buffer.view %y_b[%o0] : buffer -> view<[%n_dim]xf32>
    %z0 = scalar.constant 0.0 : f32
    %acc = scf.for %j = [%c0 to %k4 step %c1](%a = %z0 : f32) -> (f32) {{
      %x4 = vector.load %xv[%j, %c0] : view<[%k4]x4xf32> -> vector<4xf32>
      %w4bf = vector.load %wv[%grp, %j, %lane, %c0] : view<[%n_grp]x[%k4]x64x4xbf16> -> vector<4xbf16>
      %w4 = vector.extf %w4bf : vector<4xbf16> to vector<4xf32>
      %an = vector.dotf<reassoc|contract> %w4, %x4, %a : vector<4xf32>, vector<4xf32>, f32
      scf.yield %an : f32
    }}
    view.store %acc, %yv[%row_ok] : f32, view<[%n_dim]xf32>
  }}
  kernel.return
}}
check.case public @raw_bf16_case {{
  %n = check.literal value({n}) : index
  %k = check.literal value({k}) : index
  %x = check.generate.fill value(0.25) : tensor<{k}xf32>
  %w = check.generate.fill value(0.5) : tensor<{n_grp * k4 * 64 * 4}xbf16>
  %y = check.generate.fill value(0.0) : tensor<{n}xf32>
  kernel.launch @raw_bf16_gemv[%n](%n, %k, %x, %w, %y)
      : [index](index, index, tensor<{k}xf32>, tensor<{n_grp * k4 * 64 * 4}xbf16>, tensor<{n}xf32>)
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

    # 4. Abliteration hook
    ab_p50, ab_min = _run_bench(_build_abliterate_bench_loom(), "@bench_abliterate", batch_size=64, max_batches=25)
    print(f"nc16_abliterate         (3x3072 r=4):  p50={ab_p50:7.1f} us (min={ab_min:6.1f} us)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
