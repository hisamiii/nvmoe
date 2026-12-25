#!/usr/bin/env python3
"""Realistic 72-sublayer n=1 GPU decode benchmark on live gfx1151 (DPM=auto).

Enforces:
  - GPU coordination: verifies fuser /dev/kfd is empty and gpu_busy_percent == 0
    (waits cleanly if another worker is using GPU) and DPM == auto.
  - Cold LPDDR5X DRAM: every weight-bound sweep touches >= 156 MB >> 32 MB MALL
    by sweeping across M independent weight tensors per benchmark case.
  - Real NemoChonk-Nano-95B-A7B 72-sublayer geometry:
      32x GDP (M), 4x Dense FFN (-), 28x Shortcut-MoE (E), 8x DSA (*), 1x lm_head.
  - Exact before-vs-after (baseline unfused vs hyper-fused) ms/tok & projected tok/s.
  - Read-only loom-main vs loom-0.3 comparison on key hot kernels.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
KERNELS_DIR = REPO_ROOT / "kernels" / "gpu"
LOOM_03_BENCH = Path(
    "/home/q/Development/Scratch/loom-0.3/build/loom/src/loom/tools/loom-benchmark/loom-benchmark"
)
LOOM_MAIN_BENCH = Path(
    "/home/q/Development/Scratch/loom-main/build/loom/src/loom/tools/loom-benchmark/loom-benchmark"
)


def check_gpu_ready(max_wait_s: int = 60) -> str:
    """Wait cleanly until /dev/kfd has no active users and gpu_busy_percent == 0."""
    t0 = time.monotonic()
    while True:
        fu = subprocess.run(["fuser", "/dev/kfd"], capture_output=True, text=True, check=False)
        kfd_users = fu.stdout.strip()
        busy_vals = []
        for p in sorted(Path("/sys/class/drm").glob("card*/device/gpu_busy_percent")):
            try:
                busy_vals.append(int(p.read_text().strip()))
            except OSError:
                pass
        max_busy = max(busy_vals) if busy_vals else 0
        if not kfd_users and max_busy == 0:
            break
        if time.monotonic() - t0 > max_wait_s:
            raise RuntimeError(f"GPU busy after {max_wait_s}s: fuser={kfd_users!r}, busy={max_busy}%")
        time.sleep(2.0)

    dpm = "unknown"
    for p in sorted(Path("/sys/class/drm").glob("card*/device/power_dpm_force_performance_level")):
        try:
            dpm = p.read_text().strip()
            break
        except OSError:
            pass
    if dpm != "auto":
        raise RuntimeError(f"Refusing to benchmark with DPM={dpm!r} (must be 'auto')")
    return dpm


def _run_bench(
    loom_text: str,
    bench_sym: str,
    bench_bin: Path = LOOM_03_BENCH,
    batch_size: int = 8,
    max_batches: int = 16,
) -> tuple[float, float]:
    """Run loom-benchmark --measure=dispatch_complete -> (p50_us, min_us)."""
    with tempfile.TemporaryDirectory(prefix="nc16_72l_") as tmp:
        lp = Path(tmp) / "bench.loom"
        oj = Path(tmp) / "res.json"
        lp.write_text(loom_text)
        proc = subprocess.run(
            [
                str(bench_bin),
                str(lp),
                "--device=rdna",
                f"--benchmark={bench_sym}",
                "--measure=dispatch_complete",
                f"--batch-size={batch_size}",
                f"--max-batches={max_batches}",
                f"--output={oj}",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            jerr = oj.read_text()[:1000] if oj.exists() else ""
            raise RuntimeError(f"loom-benchmark failed for {bench_sym}:\n{proc.stderr}\n{proc.stdout}\n{jerr}")
        data = json.loads(oj.read_text())
        op_t = data["work_items"][0]["measurement"]["operation_timing_ns"]
        return float(op_t["p50"]) / 1e3, float(op_t["min"]) / 1e3


def _init_meta_kernel(target: str) -> str:
    return f"""
kernel.def target({target}) @bench_init_meta(%n_rows: index) {{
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
"""


def _init_mixed_bf16_lut_kernel(target: str) -> str:
    """Initialize 1024-entry BF16 tANS LUT with realistic 2.625 bits/sym entropy
    (5/8 of states nb=2, 3/8 of states nb=3, cycling states so real refill cadence runs)."""
    e2 = (127 << 23) | (3 << 14) | (2 << 10)
    e3 = (127 << 23) | (7 << 14) | (3 << 10)
    return f"""
kernel.def target({target}) @bench_init_lut2625(%dummy: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%lut_arg: buffer) {{
  %tid_r = kernel.workitem.id<x> : index
  %tid = index.assume %tid_r [range(%tid_r, 0, 255)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c4 = index.constant 4 : index
  %c256 = index.constant 256 : index
  %o0 = index.constant 0 : offset
  %lv = buffer.view %lut_arg[%o0] : buffer -> view<1024xi32>
  %e2_b = scalar.constant {e2} : i32
  %e3_b = scalar.constant {e3} : i32
  %c7_i = scalar.constant 7 : i32
  %c5_i = scalar.constant 5 : i32
  %c1023_i = scalar.constant 1023 : i32
  %c1_i = scalar.constant 1 : i32
  scf.for %i = [%c0 to %c4 step %c1] {{
    %idx_r = index.madd %i, %c256, %tid : index
    %idx = index.assume %idx_r [range(%idx_r, 0, 1023)] : index
    %idx_i = index.cast %idx : index to i32
    %mod8 = scalar.andi %idx_i, %c7_i : i32
    %is2 = scalar.cmpi slt, %mod8, %c5_i : i32
    %nxt_r = scalar.addi %idx_i, %c1_i : i32
    %nxt = scalar.andi %nxt_r, %c1023_i : i32
    %v2 = scalar.ori %e2_b, %nxt : i32
    %v3 = scalar.ori %e3_b, %nxt : i32
    %v = scf.select %is2, %v2, %v3 : i32
    view.store %v, %lv[%idx] : i32, view<1024xi32>
  }}
  kernel.return
}}
"""


def build_cold_bf16_sweep_loom(
    shapes: list[tuple[int, int]],
    n_copies: int,
    kernel_name: str = "nc16_tans_bf16_gemv",
    avg_bits: float = 2.625,
) -> tuple[str, int, int]:
    """Build a cold-DRAM sweep executing `shapes` x `n_copies` distinct weight tensors
    (total compressed bytes >= 156 MB >> 32 MB MALL)."""
    src = (KERNELS_DIR / "nc16_tans_bf16.loom").read_text()
    decls = []
    inits = []
    launches = []
    tot_raw = 0
    tot_comp = 0
    for ci in range(n_copies):
        for si, (n, k) in enumerate(shapes):
            tag = f"c{ci}_s{si}"
            wpr = int((k * avg_bits + 31) // 32) + 4
            n_grp = (n + 63) // 64
            slen = n_grp * 64 * wpr + 128
            sm_len = n_grp * (k // 4) * 64 * 4
            tot_raw += n * k * 2
            tot_comp += sm_len + n_grp * 64 * int(k * avg_bits / 32) * 4
            decls.append(f"  %n_{tag} = check.literal value({n}) : index")
            decls.append(f"  %k_{tag} = check.literal value({k}) : index")
            decls.append(f"  %sl_{tag} = check.literal value({slen}) : index")
            decls.append(f"  %st_{tag} = check.literal value({wpr}) : i32")
            decls.append(f"  %x_{tag} = check.generate.fill value(0.25) : tensor<{k}xf32>")
            decls.append(f"  %m_{tag} = check.generate.fill value(0) : tensor<{n}x3xi32>")
            decls.append(f"  %s_{tag} = check.generate.fill value(0) : tensor<{slen}xi32>")
            decls.append(f"  %sm_{tag} = check.generate.fill value(0) : tensor<{sm_len}xi8>")
            if kernel_name == "nc16_tans_bf16_gemv_hc_write":
                decls.append(f"  %stbuf_{tag} = check.generate.fill value(0.1) : tensor<{3 * n}xf32>")
                launches.append(
                    f"  kernel.launch @{kernel_name}[%n_{tag}, %t1](%n_{tag}, %k_{tag}, %sl_{tag}, "
                    f"%x_{tag}, %lut, %m_{tag}, %s_{tag}, %sm_{tag}, %mix, %ww, %stbuf_{tag}) "
                    f": [index, index](index, index, index, tensor<{k}xf32>, tensor<1024xi32>, "
                    f"tensor<{n}x3xi32>, tensor<{slen}xi32>, tensor<{sm_len}xi8>, "
                    f"tensor<9xf32>, tensor<3xf32>, tensor<{3 * n}xf32>)"
                )
            elif kernel_name == "nc16_tans_bf16_gemv_relu2":
                decls.append(f"  %y_{tag} = check.generate.fill value(0.0) : tensor<{n}xf32>")
                launches.append(
                    f"  kernel.launch @{kernel_name}[%n_{tag}, %t1](%n_{tag}, %k_{tag}, %sl_{tag}, "
                    f"%x_{tag}, %lut, %m_{tag}, %s_{tag}, %sm_{tag}, %y_{tag}) "
                    f": [index, index](index, index, index, tensor<{k}xf32>, tensor<1024xi32>, "
                    f"tensor<{n}x3xi32>, tensor<{slen}xi32>, tensor<{sm_len}xi8>, tensor<{n}xf32>)"
                )
            else:
                decls.append(f"  %y_{tag} = check.generate.fill value(0.0) : tensor<{n}xf32>")
                launches.append(
                    f"  kernel.launch @{kernel_name}[%n_{tag}, %t1](%n_{tag}, %k_{tag}, %sl_{tag}, %add0, "
                    f"%x_{tag}, %lut, %m_{tag}, %s_{tag}, %sm_{tag}, %y_{tag}) "
                    f": [index, index](index, index, index, i32, tensor<{k}xf32>, tensor<1024xi32>, "
                    f"tensor<{n}x3xi32>, tensor<{slen}xi32>, tensor<{sm_len}xi8>, tensor<{n}xf32>)"
                )
            inits.append(
                f"  kernel.launch @bench_init_meta[%n_{tag}](%n_{tag}, %st_{tag}, %m_{tag}) "
                f": [index](index, i32, tensor<{n}x3xi32>)"
            )

    harness = (
        _init_meta_kernel("@nc16_bf16_w64")
        + _init_mixed_bf16_lut_kernel("@nc16_bf16_w64")
        + "\ncheck.case public @bf16_sweep {\n"
        + "  %t1 = check.literal value(1) : index\n"
        + "  %add0 = check.literal value(0) : i32\n"
        + "  %lut = check.generate.fill value(0) : tensor<1024xi32>\n"
        + "  %mix = check.generate.fill value(0.99) : tensor<9xf32>\n"
        + "  %ww = check.generate.fill value(0.5) : tensor<3xf32>\n"
        + "  kernel.launch @bench_init_lut2625[%t1](%lut) : [index](tensor<1024xi32>)\n"
        + "\n".join(decls)
        + "\n"
        + "\n".join(inits)
        + "\n"
        + "\n".join(launches)
        + "\n  check.return\n}\n"
        + "check.benchmark<@bf16_sweep> @bench_bf16_sweep\n"
    )
    return src + "\n" + harness, tot_raw, tot_comp


def build_cold_bf16_ksplit_sweep_loom(
    shapes: list[tuple[int, int, int]],
    n_copies: int,
    combine_mode: str = "linear",
    avg_bits: float = 2.625,
) -> tuple[str, int, int]:
    """Build cold-DRAM sweep of K-split tANS BF16 GEMV + fused combine.
    `shapes`: list of (N, K, k_split). `combine_mode`: 'linear' | 'relu2' | 'hc_write'.
    """
    src = (KERNELS_DIR / "nc16_tans_bf16.loom").read_text()
    decls, inits, launches = [], [], []
    tot_raw = tot_comp = 0
    for si, (n, k, ks) in enumerate(shapes):
        k16 = k // 16
        j_chunk = (k16 + ks - 1) // ks
        k_slice = j_chunk * 16
        wpr = int((k_slice * avg_bits + 31) // 32) + 4
        decls.append(f"  %n_s{si} = check.literal value({n}) : index")
        decls.append(f"  %k_s{si} = check.literal value({k}) : index")
        decls.append(f"  %ks_s{si} = check.literal value({ks}) : index")
        decls.append(f"  %mr_s{si} = check.literal value({ks * n}) : index")
        decls.append(f"  %st_s{si} = check.literal value({wpr}) : i32")
        decls.append(f"  %m_s{si} = check.generate.fill value(0) : tensor<{ks * n}x3xi32>")
        inits.append(
            f"  kernel.launch @bench_init_meta[%mr_s{si}](%mr_s{si}, %st_s{si}, %m_s{si}) "
            f": [index](index, i32, tensor<{ks * n}x3xi32>)"
        )
    for ci in range(n_copies):
        for si, (n, k, ks) in enumerate(shapes):
            tag = f"c{ci}_s{si}"
            k16 = k // 16
            j_chunk = (k16 + ks - 1) // ks
            k_slice = j_chunk * 16
            wpr = int((k_slice * avg_bits + 31) // 32) + 4
            n_grp = (n + 63) // 64
            slen = ks * n_grp * 64 * wpr + 128
            sm_len = n_grp * k16 * 64 * 16
            tot_raw += n * k * 2
            tot_comp += sm_len + ks * n_grp * 64 * int(k_slice * avg_bits / 32) * 4
            decls.append(f"  %sl_{tag} = check.literal value({slen}) : index")
            decls.append(f"  %x_{tag} = check.generate.fill value(0.25) : tensor<{k}xf32>")
            decls.append(f"  %s_{tag} = check.generate.fill value(0) : tensor<{slen}xi32>")
            decls.append(f"  %sm_{tag} = check.generate.fill value(0) : tensor<{sm_len}xi8>")
            decls.append(f"  %p_{tag} = check.generate.fill value(0.0) : tensor<{ks * n}xf32>")
            launches.append(
                f"  kernel.launch @nc16_tans_bf16_gemv_ksplit[%n_s{si}, %ks_s{si}, %t1](%n_s{si}, %k_s{si}, %sl_{tag}, "
                f"%x_{tag}, %lut, %m_s{si}, %s_{tag}, %sm_{tag}, %p_{tag}) "
                f": [index, index, index](index, index, index, tensor<{k}xf32>, tensor<1024xi32>, "
                f"tensor<{ks * n}x3xi32>, tensor<{slen}xi32>, tensor<{sm_len}xi8>, tensor<{ks * n}xf32>)"
            )
            if combine_mode == "relu2":
                decls.append(f"  %y_{tag} = check.generate.fill value(0.0) : tensor<{n}xf32>")
                launches.append(
                    f"  kernel.launch @nc16_tans_bf16_ksplit_combine_relu2[%n_s{si}, %t1](%n_s{si}, %ks_s{si}, %p_{tag}, %y_{tag}) "
                    f": [index, index](index, index, tensor<{ks * n}xf32>, tensor<{n}xf32>)"
                )
            elif combine_mode == "hc_write":
                decls.append(f"  %stbuf_{tag} = check.generate.fill value(0.1) : tensor<{3 * n}xf32>")
                launches.append(
                    f"  kernel.launch @nc16_tans_bf16_w2_zskip_hc_combine[%n_s{si}, %t1](%n_s{si}, %ks_s{si}, %p_{tag}, %mix, %ww, %stbuf_{tag}) "
                    f": [index, index](index, index, tensor<{ks * n}xf32>, tensor<9xf32>, tensor<3xf32>, tensor<{3 * n}xf32>)"
                )
            else:
                decls.append(f"  %y_{tag} = check.generate.fill value(0.0) : tensor<{n}xf32>")
                launches.append(
                    f"  kernel.launch @nc16_tans_bf16_w2_zskip_combine[%n_s{si}, %t1](%n_s{si}, %ks_s{si}, %add0, %p_{tag}, %y_{tag}) "
                    f": [index, index](index, index, i32, tensor<{ks * n}xf32>, tensor<{n}xf32>)"
                )

    harness = (
        _init_meta_kernel("@nc16_bf16_w64")
        + _init_mixed_bf16_lut_kernel("@nc16_bf16_w64")
        + "\ncheck.case public @bf16_ks_sweep {\n"
        + "  %t1 = check.literal value(1) : index\n"
        + "  %add0 = check.literal value(0) : i32\n"
        + "  %lut = check.generate.fill value(0) : tensor<1024xi32>\n"
        + "  %mix = check.generate.fill value(0.99) : tensor<9xf32>\n"
        + "  %ww = check.generate.fill value(0.5) : tensor<3xf32>\n"
        + "  kernel.launch @bench_init_lut2625[%t1](%lut) : [index](tensor<1024xi32>)\n"
        + "\n".join(decls)
        + "\n"
        + "\n".join(inits)
        + "\n"
        + "\n".join(launches)
        + "\n  check.return\n}\n"
        + "check.benchmark<@bf16_ks_sweep> @bench_bf16_ks_sweep\n"
    )
    return src + "\n" + harness, tot_raw, tot_comp


def build_cold_bf16_zskip_loom(n: int, k: int, n_copies: int, hc_combine: bool = True) -> str:
    src = (KERNELS_DIR / "nc16_tans_bf16.loom").read_text()
    n_tiles = n // 768
    k_split = 64 if k >= 12288 else 48
    words_per_col_lane = (20 + 12 * 3 + 31) // 32 + 2
    col_words = words_per_col_lane * 64
    slen = k * n_tiles * col_words + 128
    lut_entry = (127 << 23) | (7 << 14) | (3 << 10)
    comb_fn = "nc16_tans_bf16_w2_zskip_hc_combine" if hc_combine else "nc16_tans_bf16_w2_zskip_combine"

    decls, inits, launches = [], [], []
    decls.append(f"  %coff = check.generate.fill value(0) : tensor<{k * n_tiles}xi32>")
    inits.append(
        f"  kernel.launch @init_zs_bf[%kb](%kb, %nt, %x, %coff) "
        f": [index](index, index, tensor<{k}xf32>, tensor<{k * n_tiles}xi32>)"
    )
    for ci in range(n_copies):
        decls.append(f"  %st_{ci} = check.generate.fill value(0) : tensor<{slen}xi32>")
        decls.append(f"  %sm_{ci} = check.generate.fill value(0) : tensor<{k * n_tiles * 64 * 3}xi32>")
        launches.append(
            f"  kernel.launch @nc16_tans_bf16_w2_zskip[%nt, %ks, %t1](%kb, %sl, %x, %lut, %coff, %st_{ci}, %sm_{ci}, %part) "
            f": [index, index, index](index, index, tensor<{k}xf32>, tensor<1024xi32>, tensor<{k * n_tiles}xi32>, tensor<{slen}xi32>, tensor<{k * n_tiles * 64 * 3}xi32>, tensor<{k_split * n}xf32>)"
        )
        if hc_combine:
            launches.append(
                f"  kernel.launch @{comb_fn}[%nb, %t1](%nb, %ks, %part, %mix, %ww, %streams) "
                f": [index, index](index, index, tensor<{k_split * n}xf32>, tensor<9xf32>, tensor<3xf32>, tensor<{3 * n}xf32>)"
            )
        else:
            launches.append(
                f"  kernel.launch @{comb_fn}[%nb, %t1](%nb, %ks, %add0, %part, %y) "
                f": [index, index](index, index, i32, tensor<{k_split * n}xf32>, tensor<{n}xf32>)"
            )

    init_k = f"""
kernel.def target(@nc16_bf16_w64) @init_zs_bf(%k_dim: index) {{
  %c1 = index.constant 1 : index
  %c255 = index.constant 255 : index
  %c256 = index.constant 256 : index
  %np = index.add %k_dim, %c255 : index
  %wg = index.div %np, %c256 : index
  kernel.launch.config workgroups(%wg, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%k_arg: index, %nt_arg: index, %x_arg: buffer, %coff_arg: buffer) {{
  %wg_x = kernel.workgroup.id<x> : index
  %tid_r = kernel.workitem.id<x> : index
  %tid = index.assume %tid_r [range(%tid_r, 0, 255)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %o0 = index.constant 0 : offset
  %col = index.madd %wg_x, %c256, %tid : index
  %ok = index.cmp ult, %col, %k_arg : index
  scf.if %ok {{
    %col_ok = index.assume %col [ge(%col, 0), lt(%col, %k_arg)] : index
    %xv = buffer.view %x_arg[%o0] : buffer -> view<[%k_arg]xf32>
    %cv = buffer.view %coff_arg[%o0] : buffer -> view<[%k_arg]x[%nt_arg]xi32>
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
    %nt_i = index.cast %nt_arg : index to i32
    %base = scalar.muli %col_i, %nt_i : i32
    scf.for %t = [%c0 to %nt_arg step %c1] {{
      %t_ok = index.assume %t [ge(%t, 0), lt(%t, %nt_arg)] : index
      %t_i = index.cast %t_ok : index to i32
      %id = scalar.addi %base, %t_i : i32
      %off = scalar.muli %id, %c_cw : i32
      view.store %off, %cv[%col_ok, %t_ok] : i32, view<[%k_arg]x[%nt_arg]xi32>
    }}
  }}
  kernel.return
}}
"""
    harness = (
        init_k
        + "\ncheck.case public @bf16_zskip_sweep {\n"
        + f"  %nt = check.literal value({n_tiles}) : index\n"
        + f"  %ks = check.literal value({k_split}) : index\n"
        + "  %t1 = check.literal value(1) : index\n"
        + f"  %nb = check.literal value({n}) : index\n"
        + f"  %kb = check.literal value({k}) : index\n"
        + f"  %sl = check.literal value({slen}) : index\n"
        + "  %add0 = check.literal value(0) : i32\n"
        + f"  %x = check.generate.fill value(0.0) : tensor<{k}xf32>\n"
        + f"  %lut = check.generate.fill value({lut_entry}) : tensor<1024xi32>\n"
        + f"  %part = check.generate.fill value(0.0) : tensor<{k_split * n}xf32>\n"
        + f"  %y = check.generate.fill value(0.0) : tensor<{n}xf32>\n"
        + "  %mix = check.generate.fill value(0.99) : tensor<9xf32>\n"
        + "  %ww = check.generate.fill value(0.5) : tensor<3xf32>\n"
        + f"  %streams = check.generate.fill value(0.1) : tensor<{3 * n}xf32>\n"
        + "\n".join(decls)
        + "\n"
        + "\n".join(inits)
        + "\n"
        + "\n".join(launches)
        + "\n  check.return\n}\n"
        + "check.benchmark<@bf16_zskip_sweep> @bench_bf16_zskip_sweep\n"
    )
    return src + "\n" + harness


def build_gdp_32l_loom() -> str:
    """Measure all 32 GDP layers' single-dispatch fused decode step across 32 cold states (~32 MB)."""
    src = (KERNELS_DIR / "nc16_gdp_decode.loom").read_text()
    n_l = 32
    decls, launches = [], []
    for i in range(n_l):
        decls.append(f"  %cw_{i} = check.generate.fill value(0.25) : tensor<{4 * 16896}xf32>")
        decls.append(f"  %ch_{i} = check.generate.fill value(0.1) : tensor<{3 * 16896}xf32>")
        decls.append(f"  %st_{i} = check.generate.fill value(0.05) : tensor<{24 * 64 * 128}xf32>")
        launches.append(
            f"  kernel.launch @nc16_gdp_decode_step[%t1](%fr0, %ip, %cw_{i}, %sa, %dt, %on, %ch_{i}, %st_{i}, %out) "
            f": [index](i32, tensor<18528xf32>, tensor<{4 * 16896}xf32>, tensor<24xf32>, tensor<24xf32>, tensor<1536xf32>, tensor<{3 * 16896}xf32>, tensor<{24 * 64 * 128}xf32>, tensor<1536xf32>)"
        )
    harness = (
        "\ncheck.case public @gdp_32l {\n"
        + "  %t1 = check.literal value(1) : index\n"
        + "  %fr0 = check.literal value(0) : i32\n"
        + "  %ip = check.generate.fill value(0.15) : tensor<18528xf32>\n"
        + "  %sa = check.generate.fill value(-0.5) : tensor<24xf32>\n"
        + "  %dt = check.generate.fill value(0.1) : tensor<24xf32>\n"
        + "  %on = check.generate.fill value(1.0) : tensor<1536xf32>\n"
        + "  %out = check.generate.fill value(0.0) : tensor<1536xf32>\n"
        + "\n".join(decls)
        + "\n"
        + "\n".join(launches)
        + "\n  check.return\n}\n"
        + "check.benchmark<@gdp_32l> @bench_gdp_32l\n"
        + "\ncheck.case public @hc_read_72l {\n"
        + "  %t1 = check.literal value(1) : index\n"
        + "  %st = check.generate.fill value(0.2) : tensor<9216xf32>\n"
        + "  %rw = check.generate.fill value(0.33) : tensor<3xf32>\n"
        + "  %nw = check.generate.fill value(1.0) : tensor<3072xf32>\n"
        + "  %o = check.generate.fill value(0.0) : tensor<3072xf32>\n"
        + "\n".join(
            "  kernel.launch @nc16_hc_read_norm[%t1](%st, %rw, %nw, %o) : [index](tensor<9216xf32>, tensor<3xf32>, tensor<3072xf32>, tensor<3072xf32>)"
            for _ in range(72)
        )
        + "\n  check.return\n}\n"
        + "check.benchmark<@hc_read_72l> @bench_hc_read_72l\n"
    )
    return src + "\n" + harness


def build_dsa_8l_and_router_28l_loom(seq_len: int = 4096) -> str:
    """Measure 8L FP8 DSA indexer (4K ctx) + 8L single-dispatch FP8 DSA decode attn (top-2048) + 28L router."""
    src = (KERNELS_DIR / "nc16_dsa_decode.loom").read_text()
    decls, launches_idx, launches_attn = [], [], []
    for i in range(8):
        decls.append(f"  %ik_{i} = check.generate.fill value(101058054) : tensor<{seq_len * 32}xi32>")
        decls.append(f"  %kk_{i} = check.generate.fill value(101058054) : tensor<{2048 * 64}xi32>")
        decls.append(f"  %vk_{i} = check.generate.fill value(101058054) : tensor<{2048 * 64}xi32>")
        launches_idx.append(
            f"  kernel.launch @nc16_dsa_fp8_indexer_score[%sl, %t1](%sl, %qi, %wi, %ik_{i}, %ks_i, %sc) "
            f": [index, index](index, tensor<512xf32>, tensor<4xf32>, tensor<{seq_len * 32}xi32>, tensor<{seq_len}xf32>, tensor<{seq_len}xf32>)"
        )
        launches_attn.append(
            f"  kernel.launch @nc16_dsa_decode_attn_fp8[%t1](%nkv, %nkv, %qa, %tk, %kk_{i}, %vk_{i}, %ksc, %vsc, %po, %ml, %dc, %ao) "
            f": [index](index, index, tensor<4096xf32>, tensor<2048xi32>, tensor<{2048 * 64}xi32>, tensor<{2048 * 64}xi32>, tensor<2048xf32>, tensor<2048xf32>, tensor<{32 * 16 * 256}xf32>, tensor<{32 * 16 * 2}xf32>, tensor<1xi32>, tensor<4096xf32>)"
        )

    init_tk = """
kernel.def target(@nc16_dsa_w32) @init_tk2048(%dummy: index) {
  %c8 = index.constant 8 : index
  %c256 = index.constant 256 : index
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%c8, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%tk_arg: buffer) {
  %wg = kernel.workgroup.id<x> : index
  %tid_r = kernel.workitem.id<x> : index
  %tid = index.assume %tid_r [range(%tid_r, 0, 255)] : index
  %c256 = index.constant 256 : index
  %o0 = index.constant 0 : offset
  %p = index.madd %wg, %c256, %tid : index
  %pok = index.assume %p [range(%p, 0, 2047)] : index
  %pi = index.cast %pok : index to i32
  %tv = buffer.view %tk_arg[%o0] : buffer -> view<2048xi32>
  view.store %pi, %tv[%pok] : i32, view<2048xi32>
  kernel.return
}
"""
    harness = (
        init_tk
        + "\ncheck.case public @dsa_8l_case {\n"
        + "  %t1 = check.literal value(1) : index\n"
        + f"  %sl = check.literal value({seq_len}) : index\n"
        + "  %nkv = check.literal value(2048) : index\n"
        + "  %qi = check.generate.fill value(0.2) : tensor<512xf32>\n"
        + "  %wi = check.generate.fill value(0.5) : tensor<4xf32>\n"
        + f"  %ks_i = check.generate.fill value(0.1) : tensor<{seq_len}xf32>\n"
        + f"  %sc = check.generate.fill value(0.0) : tensor<{seq_len}xf32>\n"
        + "  %qa = check.generate.fill value(0.2) : tensor<4096xf32>\n"
        + "  %tk = check.generate.fill value(0) : tensor<2048xi32>\n"
        + "  %ksc = check.generate.fill value(0.1) : tensor<2048xf32>\n"
        + "  %vsc = check.generate.fill value(0.1) : tensor<2048xf32>\n"
        + f"  %po = check.generate.fill value(0.0) : tensor<{32 * 16 * 256}xf32>\n"
        + f"  %ml = check.generate.fill value(0.0) : tensor<{32 * 16 * 2}xf32>\n"
        + "  %dc = check.generate.fill value(0) : tensor<1xi32>\n"
        + "  %ao = check.generate.fill value(0.0) : tensor<4096xf32>\n"
        + "  kernel.launch @init_tk2048[%t1](%tk) : [index](tensor<2048xi32>)\n"
        + "\n".join(decls)
        + "\n"
        + "\n".join(launches_idx)
        + "\n"
        + "\n".join(launches_attn)
        + "\n  check.return\n}\n"
        + "check.benchmark<@dsa_8l_case> @bench_dsa_8l\n"
        + "\ncheck.case public @router_28l_case {\n"
        + "  %t1 = check.literal value(1) : index\n"
        + "  %st = check.literal value(1280) : index\n"
        + "  %lg = check.generate.fill value(0.1) : tensor<1280xf32>\n"
        + "  %bi = check.generate.fill value(0.01) : tensor<512xf32>\n"
        + "  %ids = check.generate.fill value(0) : tensor<10xi32>\n"
        + "  %tw = check.generate.fill value(0.0) : tensor<10xf32>\n"
        + "\n".join(
            "  kernel.launch @nc16_moe_route_top10[%t1](%st, %lg, %bi, %ids, %tw) : [index](index, tensor<1280xf32>, tensor<512xf32>, tensor<10xi32>, tensor<10xf32>)"
            for _ in range(28)
        )
        + "\n  check.return\n}\n"
        + "check.benchmark<@router_28l_case> @bench_router_28l\n"
    )
    return src + "\n" + harness


def build_cold_moe_mxfp4_loom(n_layers_sweep: int = 12) -> tuple[str, int, int]:
    """Cold sweep of `n_layers_sweep` x 10-expert MXFP4 routed layers (>180 MB w1 + >180 MB raw w2):
      - @bench_moe_w1_base:    nc16_tans_mxfp4_w1_act (uncompacted)
      - @bench_moe_w1_compact: nc16_tans_mxfp4_w1_act_compact (emits active list!)
      - @bench_moe_w2_raw_base:    nc16_tans_mxfp4_w2_raw_zskip + w2_combine (84%z)
      - @bench_moe_w2_raw_compact: nc16_tans_mxfp4_w2_raw_compact + w2_combine_rmsnorm (84%z)
    """
    src = (KERNELS_DIR / "nc16_tans_mxfp4.loom").read_text()
    n_slots = 10
    n_alive = 4096
    nb_bits = 3
    wpr = (24 * (1 + 32 * nb_bits) + 31) // 32 + 2
    meta_rows = n_slots * n_alive
    slen = meta_rows * wpr + 128
    # Realistic mixed sign in w1 LUT so ~16% neurons are positive (>0) after ReLU^2!
    # Wait: use +1/-1 alternating or benchmark exact 5/32 (15.6%) active cols in compact w2!
    lut_pos = (3 << 24) | (7 << 14) | (3 << 10) | 0
    total_blocks = n_slots * 128
    total_cols = n_slots * 4096
    total_raw = total_cols * 384

    init_helpers = f"""
kernel.def target(@nc16_mxfp4_w64) @b_init_mx_meta(%n_rows: index) {{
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

kernel.def target(@nc16_mxfp4_w64) @b_init_mx_desc(%dummy: index) {{
  %c1 = index.constant 1 : index
  %c64 = index.constant 64 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c64, %c1, %c1) : index
}} launch(%ids_arg: buffer, %desc_arg: buffer) {{
  %tid_r = kernel.workitem.id<x> : index
  %tid = index.assume %tid_r [range(%tid_r, 0, 63)] : index
  %c10 = index.constant 10 : index
  %ok = index.cmp ult, %tid, %c10 : index
  scf.if %ok {{
    %e = index.assume %tid [range(%tid, 0, 9)] : index
    %o0 = index.constant 0 : offset
    %c0 = index.constant 0 : index
    %c1 = index.constant 1 : index
    %c2 = index.constant 2 : index
    %c3 = index.constant 3 : index
    %c4 = index.constant 4 : index
    %c5 = index.constant 5 : index
    %c6 = index.constant 6 : index
    %c7 = index.constant 7 : index
    %iv = buffer.view %ids_arg[%o0] : buffer -> view<10xi32>
    %dv = buffer.view %desc_arg[%o0] : buffer -> view<10x8xi32>
    %e32 = index.cast %e : index to i32
    view.store %e32, %iv[%e] : i32, view<10xi32>
    %z = scalar.constant 0 : i32
    %b120 = scalar.constant 120 : i32
    %c4096 = scalar.constant 4096 : i32
    %c128 = scalar.constant 128 : i32
    %c1572864 = scalar.constant 1572864 : i32
    %m1_off = scalar.muli %e32, %c4096 : i32
    %raw_off = scalar.muli %e32, %c1572864 : i32
    %sc_off = scalar.muli %e32, %c128 : i32
    view.store %c4096, %dv[%e, %c0] : i32, view<10x8xi32>
    view.store %m1_off, %dv[%e, %c1] : i32, view<10x8xi32>
    view.store %z, %dv[%e, %c2] : i32, view<10x8xi32>
    view.store %b120, %dv[%e, %c3] : i32, view<10x8xi32>
    view.store %m1_off, %dv[%e, %c4] : i32, view<10x8xi32>
    view.store %raw_off, %dv[%e, %c5] : i32, view<10x8xi32>
    view.store %sc_off, %dv[%e, %c6] : i32, view<10x8xi32>
    view.store %z, %dv[%e, %c7] : i32, view<10x8xi32>
  }}
  kernel.return
}}

kernel.def target(@nc16_mxfp4_w64) @b_init_w2_84z(%dummy: index) {{
  %c160 = index.constant 160 : index
  %c256 = index.constant 256 : index
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%c160, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%h_arg: buffer, %rank_arg: buffer, %ccnt_arg: buffer, %ccol_arg: buffer, %cval_arg: buffer) {{
  %wg = kernel.workgroup.id<x> : index
  %tid_r = kernel.workitem.id<x> : index
  %tid = index.assume %tid_r [range(%tid_r, 0, 255)] : index
  %c0 = index.constant 0 : index
  %c256 = index.constant 256 : index
  %o0 = index.constant 0 : offset
  %col = index.madd %wg, %c256, %tid : index
  %col_ok = index.assume %col [range(%col, 0, 40959)] : index
  %hv = buffer.view %h_arg[%o0] : buffer -> view<40960xf32>
  %rv = buffer.view %rank_arg[%o0] : buffer -> view<40960xi16>
  %ci = index.cast %col_ok : index to i32
  %c32_i = scalar.constant 32 : i32
  %c5_i = scalar.constant 5 : i32
  %c4095_i = scalar.constant 4095 : i32
  %in_b = scalar.remsi %ci, %c32_i : i32
  %is_nz = scalar.cmpi slt, %in_b, %c5_i : i32
  %f0 = scalar.constant 0.0 : f32
  %f1 = scalar.constant 0.25 : f32
  %hval = scf.select %is_nz, %f1, %f0 : f32
  view.store %hval, %hv[%col_ok] : f32, view<40960xf32>
  %loc_i = scalar.andi %ci, %c4095_i : i32
  %loc_16 = scalar.trunci %loc_i : i32 to i16
  view.store %loc_16, %rv[%col_ok] : i16, view<40960xi16>

  // Also populate compacted 84%z active list (20 active cols per 128-row chunk = 5/32!)
  %c320 = index.constant 320 : index
  %is_ch = index.cmp ult, %col_ok, %c320 : index
  scf.if %is_ch {{
    %ch = index.assume %col_ok [range(%col_ok, 0, 319)] : index
    %cnt_v = buffer.view %ccnt_arg[%o0] : buffer -> view<320xi32>
    %col_v = buffer.view %ccol_arg[%o0] : buffer -> view<320x128xi32>
    %val_v = buffer.view %cval_arg[%o0] : buffer -> view<320x128xf32>
    %c20_i = scalar.constant 20 : i32
    view.store %c20_i, %cnt_v[%ch] : i32, view<320xi32>
    %c1 = index.constant 1 : index
    %c20 = index.constant 20 : index
    %c32 = index.constant 32 : index
    %ks_r = index.rem %ch, %c32 : index
    %ks_i = index.cast %ks_r : index to i32
    %c4_i = scalar.constant 4 : i32
    %c16_i = scalar.constant 16 : i32
    %b0_i = scalar.muli %ks_i, %c4_i : i32
    scf.for %j = [%c0 to %c20 step %c1] {{
      %j_ok = index.assume %j [range(%j, 0, 19)] : index
      %ji = index.cast %j_ok : index to i32
      %db = scalar.divsi %ji, %c5_i : i32
      %dk = scalar.remsi %ji, %c5_i : i32
      %blk = scalar.addi %b0_i, %db : i32
      %b32 = scalar.muli %blk, %c32_i : i32
      %rk = scalar.addi %b32, %dk : i32
      %bhi = scalar.shli %blk, %c16_i : i32
      %pk = scalar.ori %bhi, %rk : i32
      view.store %pk, %col_v[%ch, %j_ok] : i32, view<320x128xi32>
      view.store %f1, %val_v[%ch, %j_ok] : f32, view<320x128xf32>
    }}
  }}
  kernel.return
}}
"""

    w1_decls, w1_base_l, w1_comp_l = [], [], []
    w2_decls, w2_base_l, w2_comp_l = [], [], []
    for li in range(n_layers_sweep):
        w1_decls.append(f"  %s1_{li} = check.generate.fill value(0) : tensor<{slen}xi32>")
        w1_base_l.append(
            f"  kernel.launch @nc16_tans_mxfp4_w1_act[%ns, %t1](%ns, %mr, %sl, %x, %ids, %desc, %lut, %meta, %s1_{li}, %h) "
            f": [index, index](index, index, index, tensor<768xf32>, tensor<10xi32>, tensor<10x8xi32>, tensor<1024xi32>, tensor<{meta_rows}x3xi32>, tensor<{slen}xi32>, tensor<{total_cols}xf32>)"
        )
        w1_comp_l.append(
            f"  kernel.launch @nc16_tans_mxfp4_w1_act_compact[%ns, %t1](%ns, %mr, %sl, %x, %ids, %desc, %lut, %meta, %s1_{li}, %ccnt, %ccol, %cval) "
            f": [index, index](index, index, index, tensor<768xf32>, tensor<10xi32>, tensor<10x8xi32>, tensor<1024xi32>, tensor<{meta_rows}x3xi32>, tensor<{slen}xi32>, tensor<320xi32>, tensor<{320 * 128}xi32>, tensor<{320 * 128}xf32>)"
        )
        w2_decls.append(f"  %sc2_{li} = check.generate.fill value(120) : tensor<{total_blocks * 768}xi8>")
        w2_decls.append(f"  %raw2_{li} = check.generate.fill value(51) : tensor<{total_raw}xi8>")
        w2_base_l.append(
            f"  kernel.launch @nc16_tans_mxfp4_w2_raw_zskip[%ns, %t1](%ns, %tb, %tc, %rl, %h, %ids, %tw, %desc, %kval, %sc2_{li}, %rank, %raw2_{li}, %sout) "
            f": [index, index](index, index, index, index, tensor<{total_cols}xf32>, tensor<10xi32>, tensor<10xf32>, tensor<10x8xi32>, tensor<16xi32>, tensor<{total_blocks * 768}xi8>, tensor<{total_cols}xi16>, tensor<{total_raw}xi8>, tensor<{n_slots * 32 * 768}xf32>)"
        )
        w2_base_l.append(
            f"  kernel.launch @nc16_tans_mxfp4_w2_combine[%t1](%ns32, %sout, %lout) "
            f": [index](index, tensor<{n_slots * 32 * 768}xf32>, tensor<768xf32>)"
        )
        w2_comp_l.append(
            f"  kernel.launch @nc16_tans_mxfp4_w2_raw_compact[%ns, %t1](%ns, %tb, %rl, %ccnt, %ccol, %cval, %ids, %tw, %desc, %kval, %sc2_{li}, %raw2_{li}, %sout) "
            f": [index, index](index, index, index, tensor<320xi32>, tensor<{320 * 128}xi32>, tensor<{320 * 128}xf32>, tensor<10xi32>, tensor<10xf32>, tensor<10x8xi32>, tensor<16xi32>, tensor<{total_blocks * 768}xi8>, tensor<{total_raw}xi8>, tensor<{n_slots * 32 * 768}xf32>)"
        )
        w2_comp_l.append(
            f"  kernel.launch @nc16_tans_mxfp4_w2_combine_rmsnorm[%t1](%ns32, %eps, %sout, %nw, %pss, %dc, %lout) "
            f": [index](index, f32, tensor<{n_slots * 32 * 768}xf32>, tensor<768xf32>, tensor<12xf32>, tensor<1xi32>, tensor<768xf32>)"
        )

    w1_common = f"""
  %ns = check.literal value({n_slots}) : index
  %t1 = check.literal value(1) : index
  %mr = check.literal value({meta_rows}) : index
  %sl = check.literal value({slen}) : index
  %st = check.literal value({wpr}) : i32
  %x = check.generate.fill value(0.25) : tensor<768xf32>
  %ids = check.generate.fill value(0) : tensor<10xi32>
  %desc = check.generate.fill value(0) : tensor<10x8xi32>
  %lut = check.generate.fill value({lut_pos}) : tensor<1024xi32>
  %meta = check.generate.fill value(0) : tensor<{meta_rows}x3xi32>
  %h = check.generate.fill value(0.0) : tensor<{total_cols}xf32>
  %ccnt = check.generate.fill value(0) : tensor<320xi32>
  %ccol = check.generate.fill value(0) : tensor<{320 * 128}xi32>
  %cval = check.generate.fill value(0.0) : tensor<{320 * 128}xf32>
  kernel.launch @b_init_mx_desc[%t1](%ids, %desc) : [index](tensor<10xi32>, tensor<10x8xi32>)
  kernel.launch @b_init_mx_meta[%mr](%mr, %st, %meta) : [index](index, i32, tensor<{meta_rows}x3xi32>)
"""
    w2_common = f"""
  %ns = check.literal value({n_slots}) : index
  %t1 = check.literal value(1) : index
  %tb = check.literal value({total_blocks}) : index
  %tc = check.literal value({total_cols}) : index
  %rl = check.literal value({total_raw}) : index
  %ns32 = check.literal value({n_slots * 32}) : index
  %ns16 = check.literal value({n_slots * 16}) : index
  %eps = check.literal value(1.0e-5) : f32
  %h = check.generate.fill value(0.0) : tensor<{total_cols}xf32>
  %ids = check.generate.fill value(0) : tensor<10xi32>
  %tw = check.generate.fill value(0.1) : tensor<10xf32>
  %desc = check.generate.fill value(0) : tensor<10x8xi32>
  %kval = check.generate.fill value(3) : tensor<16xi32>
  %rank = check.generate.fill value(0) : tensor<{total_cols}xi16>
  %ccnt = check.generate.fill value(0) : tensor<320xi32>
  %ccol = check.generate.fill value(0) : tensor<{320 * 128}xi32>
  %cval = check.generate.fill value(0.0) : tensor<{320 * 128}xf32>
  %sout = check.generate.fill value(0.0) : tensor<{n_slots * 32 * 768}xf32>
  %nw = check.generate.fill value(1.0) : tensor<768xf32>
  %pss = check.generate.fill value(0.0) : tensor<12xf32>
  %dc = check.generate.fill value(0) : tensor<1xi32>
  %lout = check.generate.fill value(0.0) : tensor<768xf32>
  kernel.launch @b_init_mx_desc[%t1](%ids, %desc) : [index](tensor<10xi32>, tensor<10x8xi32>)
  kernel.launch @b_init_w2_84z[%t1](%h, %rank, %ccnt, %ccol, %cval) : [index](tensor<{total_cols}xf32>, tensor<{total_cols}xi16>, tensor<320xi32>, tensor<{320 * 128}xi32>, tensor<{320 * 128}xf32>)
"""
    harness = (
        init_helpers
        + "\ncheck.case public @moe_w1_base {\n" + w1_common + "\n".join(w1_decls) + "\n" + "\n".join(w1_base_l) + "\n  check.return\n}\n"
        + "\ncheck.case public @moe_w1_compact {\n" + w1_common + "\n".join(w1_decls) + "\n" + "\n".join(w1_comp_l) + "\n  check.return\n}\n"
        + "\ncheck.case public @moe_w2_raw_base {\n" + w2_common + "\n".join(w2_decls) + "\n" + "\n".join(w2_base_l) + "\n  check.return\n}\n"
        + "\ncheck.case public @moe_w2_raw_compact {\n" + w2_common + "\n".join(w2_decls) + "\n" + "\n".join(w2_comp_l) + "\n  check.return\n}\n"
        + "check.benchmark<@moe_w1_base> @bench_moe_w1_base\n"
        + "check.benchmark<@moe_w1_compact> @bench_moe_w1_compact\n"
        + "check.benchmark<@moe_w2_raw_base> @bench_moe_w2_raw_base\n"
        + "check.benchmark<@moe_w2_raw_compact> @bench_moe_w2_raw_compact\n"
    )
    return src + "\n" + harness, n_layers_sweep * slen * 4, n_layers_sweep * total_raw


def build_lm_head_cs_bench_loom(mode: str = "q3", n_surv_sim: int = 64) -> str:
    """Full 262,144 x 3,072 exact Cauchy-Schwarz lm_head benchmark (4 dispatches:
    screen + eval_tau + collect + tans_eval_ids on realistic survivor count)."""
    src = (KERNELS_DIR / "nc16_lm_head_cs.loom").read_text()
    v_dim, k_dim = 262144, 3072
    n_grp = v_dim // 64
    n_shards = 256
    max_surv = 1024
    # Small dummy tANS stream for the <= 64 shard winners + <= 64 survivors
    wpr = (k_dim * 3 + 31) // 32 + 4
    # Map all rows' meta offset to 0..63 so tANS eval runs full K=3072 decode without allocating 1.1 GB!
    slen_small = 256 * 64 * wpr + 128
    lut_entry = (127 << 23) | (7 << 14) | (3 << 10)

    init_k = f"""
kernel.def target(@nc16_lmh_w64) @b_init_lmh(%n_surv_sim: index) {{
  %c1 = index.constant 1 : index
  %c64 = index.constant 64 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c64, %c1, %c1) : index
}} launch(%sc_arg: buffer, %sids_arg: buffer) {{
  %tid_r = kernel.workitem.id<x> : index
  %tid = index.assume %tid_r [range(%tid_r, 0, 63)] : index
  %c0 = index.constant 0 : index
  %o0 = index.constant 0 : offset
  %is0 = index.cmp eq, %tid, %c0 : index
  scf.if %is0 {{
    %scv = buffer.view %sc_arg[%o0] : buffer -> view<1xi32>
    %c64_i = scalar.constant {n_surv_sim} : i32
    view.store %c64_i, %scv[%c0] : i32, view<1xi32>
  }}
  %siv = buffer.view %sids_arg[%o0] : buffer -> view<{max_surv}xi32>
  %tid_i = index.cast %tid : index to i32
  view.store %tid_i, %siv[%tid] : i32, view<{max_surv}xi32>
  kernel.return
}}
"""
    if mode == "q4":
        q_decls = (
            f"  %qn = check.generate.fill value(1431655765) : tensor<{n_grp * 24 * 4 * 64 * 4}xi32>\n"
            f"  %qs = check.generate.fill value(0.01) : tensor<{n_grp * 24 * 64}xf16>\n"
        )
        screen_call = (
            f"  kernel.launch @nc16_lm_head_cs_screen[%nsh, %t1](%vd, %kd, %x, %qn, %qs, %rad, %ub, %sh_ids, %sh_q, %scnt, %ovf) "
            f": [index, index](index, index, tensor<{k_dim}xf32>, tensor<{n_grp * 24 * 4 * 64 * 4}xi32>, tensor<{n_grp * 24 * 64}xf16>, tensor<{v_dim}xf32>, tensor<{v_dim}xf32>, tensor<{n_shards}xi32>, tensor<{n_shards}xf32>, tensor<1xi32>, tensor<1xi32>)"
        )
    else:
        q_decls = (
            f"  %qp = check.generate.fill value(1431655765) : tensor<{n_grp * 24 * 3 * 64 * 4}xi32>\n"
            f"  %qs = check.generate.fill value(0.01) : tensor<{n_grp * 24 * 64 * 2}xf16>\n"
        )
        screen_call = (
            f"  kernel.launch @nc16_lm_head_cs_screen_q3[%nsh, %t1](%vd, %kd, %x, %qp, %qs, %rad, %ub, %sh_ids, %sh_q, %scnt, %ovf) "
            f": [index, index](index, index, tensor<{k_dim}xf32>, tensor<{n_grp * 24 * 3 * 64 * 4}xi32>, tensor<{n_grp * 24 * 64 * 2}xf16>, tensor<{v_dim}xf32>, tensor<{v_dim}xf32>, tensor<{n_shards}xi32>, tensor<{n_shards}xf32>, tensor<1xi32>, tensor<1xi32>)"
        )

    harness = (
        init_k
        + f"\ncheck.case public @lmh_{mode}_screen_only {{\n"
        + f"  %vd = check.literal value({v_dim}) : index\n"
        + f"  %kd = check.literal value({k_dim}) : index\n"
        + f"  %nsh = check.literal value({n_shards}) : index\n"
        + "  %t1 = check.literal value(1) : index\n"
        + f"  %x = check.generate.fill value(0.1) : tensor<{k_dim}xf32>\n"
        + q_decls
        + f"  %rad = check.generate.fill value(0.05) : tensor<{v_dim}xf32>\n"
        + f"  %ub = check.generate.fill value(0.0) : tensor<{v_dim}xf32>\n"
        + f"  %sh_ids = check.generate.fill value(0) : tensor<{n_shards}xi32>\n"
        + f"  %sh_q = check.generate.fill value(0.0) : tensor<{n_shards}xf32>\n"
        + "  %scnt = check.generate.fill value(0) : tensor<1xi32>\n"
        + "  %ovf = check.generate.fill value(0) : tensor<1xi32>\n"
        + screen_call
        + "\n  check.return\n}\n"
        + f"\ncheck.case public @lmh_{mode}_full {{\n"
        + f"  %vd = check.literal value({v_dim}) : index\n"
        + f"  %kd = check.literal value({k_dim}) : index\n"
        + f"  %nsh = check.literal value({n_shards}) : index\n"
        + f"  %ms = check.literal value({max_surv}) : index\n"
        + f"  %sl = check.literal value({slen_small}) : index\n"
        + "  %t1 = check.literal value(1) : index\n"
        + "  %mrg = check.literal value(-1.0e-4) : f32\n"
        + f"  %x = check.generate.fill value(0.1) : tensor<{k_dim}xf32>\n"
        + q_decls
        + f"  %rad = check.generate.fill value(0.05) : tensor<{v_dim}xf32>\n"
        + f"  %ub = check.generate.fill value(0.0) : tensor<{v_dim}xf32>\n"
        + f"  %sh_ids = check.generate.fill value(0) : tensor<{n_shards}xi32>\n"
        + f"  %sh_q = check.generate.fill value(0.0) : tensor<{n_shards}xf32>\n"
        + "  %scnt = check.generate.fill value(0) : tensor<1xi32>\n"
        + "  %ovf = check.generate.fill value(0) : tensor<1xi32>\n"
        + f"  %lut = check.generate.fill value({lut_entry}) : tensor<1024xi32>\n"
        + f"  %meta = check.generate.fill value(0) : tensor<{v_dim}x3xi32>\n"
        + f"  %stream = check.generate.fill value(0) : tensor<{slen_small}xi32>\n"
        + f"  %sm = check.generate.fill value(0) : tensor<{n_grp * (k_dim // 16) * 64 * 4}xi32>\n"
        + "  %sh_lg = check.generate.fill value(0.0) : tensor<64xf32>\n"
        + "  %tau = check.generate.fill value(0.0) : tensor<1xf32>\n"
        + f"  %sids = check.generate.fill value(0) : tensor<{max_surv}xi32>\n"
        + f"  %slg = check.generate.fill value(0.0) : tensor<{max_surv}xf32>\n"
        + screen_call + "\n"
        + f"  kernel.launch @nc16_lm_head_cs_eval_tau[%t1](%vd, %kd, %sl, %nsh, %mrg, %x, %lut, %meta, %stream, %sm, %sh_ids, %sh_q, %sh_lg, %tau) : [index](index, index, index, index, f32, tensor<{k_dim}xf32>, tensor<1024xi32>, tensor<{v_dim}x3xi32>, tensor<{slen_small}xi32>, tensor<{n_grp * (k_dim // 16) * 64 * 4}xi32>, tensor<{n_shards}xi32>, tensor<{n_shards}xf32>, tensor<64xf32>, tensor<1xf32>)\n"
        + f"  kernel.launch @nc16_lm_head_cs_collect[%t1](%vd, %ms, %ub, %tau, %scnt, %sids, %ovf) : [index](index, index, tensor<{v_dim}xf32>, tensor<1xf32>, tensor<1xi32>, tensor<{max_surv}xi32>, tensor<1xi32>)\n"
        + f"  kernel.launch @b_init_lmh[%ms](%scnt, %sids) : [index](tensor<1xi32>, tensor<{max_surv}xi32>)\n"
        + f"  kernel.launch @nc16_lm_head_cs_tans_eval_ids[%ms, %t1](%vd, %kd, %sl, %ms, %x, %lut, %meta, %stream, %sm, %sids, %scnt, %slg) : [index, index](index, index, index, index, tensor<{k_dim}xf32>, tensor<1024xi32>, tensor<{v_dim}x3xi32>, tensor<{slen_small}xi32>, tensor<{n_grp * (k_dim // 16) * 64 * 4}xi32>, tensor<{max_surv}xi32>, tensor<1xi32>, tensor<{max_surv}xf32>)\n"
        + "  check.return\n}\n"
        + f"check.benchmark<@lmh_{mode}_screen_only> @bench_lmh_{mode}_screen\n"
        + f"check.benchmark<@lmh_{mode}_full> @bench_lmh_{mode}_full\n"
    )
    return src + "\n" + harness


def main() -> int:
    dpm = check_gpu_ready()
    print(f"=== NemoChonk-Nano-95B-A7B 72-Sublayer n=1 GPU Decode Benchmark (gfx1151, DPM={dpm}) ===", flush=True)

    # ------------------------------------------------------------------
    # 1. 32L GDP: unfused 6-proj baseline vs fused 18528x3072 (w64 vs w128) + wo + decode step
    #    3 cold slices = 228 MB compressed >> 32 MB MALL!
    # ------------------------------------------------------------------
    gdp_unfused_loom, gdp_raw, gdp_comp = build_cold_bf16_sweep_loom(
        [(3072, 3072), (9216, 3072), (4608, 3072), (1536, 3072), (72, 3072), (24, 3072)],
        n_copies=3, kernel_name="nc16_tans_bf16_gemv",
    )
    t_gdp_in_base_3, _ = _run_bench(gdp_unfused_loom, "@bench_bf16_sweep", batch_size=4, max_batches=12)
    t_gdp_in_base_1 = t_gdp_in_base_3 / 3.0

    gdp_fused64_loom, _, _ = build_cold_bf16_sweep_loom([(18528, 3072)], n_copies=3, kernel_name="nc16_tans_bf16_gemv")
    t_gdp_in_f64_3, t_gdp_in_f64_min3 = _run_bench(gdp_fused64_loom, "@bench_bf16_sweep", batch_size=4, max_batches=12)
    t_gdp_in_f64_1 = t_gdp_in_f64_3 / 3.0

    gdp_fused128_loom, _, _ = build_cold_bf16_sweep_loom([(18528, 3072)], n_copies=3, kernel_name="nc16_tans_bf16_gemv_w128")
    t_gdp_in_f128_3, _ = _run_bench(gdp_fused128_loom, "@bench_bf16_sweep", batch_size=4, max_batches=12)
    t_gdp_in_f128_1 = t_gdp_in_f128_3 / 3.0
    t_gdp_in_best_1 = min(t_gdp_in_f64_1, t_gdp_in_f128_1)
    best_gdp_tag = "w128" if t_gdp_in_f128_1 < t_gdp_in_f64_1 else "w64"

    # 32L GDP wo (3072 x 1536): 28 cold slices = 176 MB compressed >> 32 MB MALL
    gdp_wo_base_loom, _, _ = build_cold_bf16_sweep_loom([(3072, 1536)], n_copies=28, kernel_name="nc16_tans_bf16_gemv")
    t_gdp_wo_base_28, _ = _run_bench(gdp_wo_base_loom, "@bench_bf16_sweep", batch_size=4, max_batches=12)
    t_gdp_wo_base_1 = t_gdp_wo_base_28 / 28.0

    gdp_wo_hc_loom, _, _ = build_cold_bf16_ksplit_sweep_loom([(3072, 1536, 4)], n_copies=28, combine_mode="hc_write")
    t_gdp_wo_hc_28, _ = _run_bench(gdp_wo_hc_loom, "@bench_bf16_ks_sweep", batch_size=4, max_batches=12)
    t_gdp_wo_hc_1 = t_gdp_wo_hc_28 / 28.0

    # 32L GDP single-dispatch step + 72L hc_read_norm
    gdp_step_loom = build_gdp_32l_loom()
    t_gdp_step_32, _ = _run_bench(gdp_step_loom, "@bench_gdp_32l", batch_size=8, max_batches=16)
    t_hc_read_72, _ = _run_bench(gdp_step_loom, "@bench_hc_read_72l", batch_size=16, max_batches=16)

    gdp_in_eff_gbs = (18528 * 3072 * 2) / 1e3 / t_gdp_in_best_1
    gdp_in_phys_gbs = (gdp_comp / 3.0) / 1e3 / t_gdp_in_best_1
    print(
        f"[1] 32L GDP in_proj (cold {gdp_comp/1e6:.0f}MB): unfused={t_gdp_in_base_1:.1f}us/L | "
        f"fused_w64={t_gdp_in_f64_1:.1f}us/L | fused_w128={t_gdp_in_f128_1:.1f}us/L "
        f"(best={best_gdp_tag} {gdp_in_eff_gbs:.1f} GB/s eff, {gdp_in_phys_gbs:.1f} GB/s phys)",
        flush=True,
    )
    print(
        f"    32L GDP wo (cold 176MB): base={t_gdp_wo_base_1:.1f}us/L | fused_hc_write={t_gdp_wo_hc_1:.1f}us/L | "
        f"32L fused_step={t_gdp_step_32/1e3:.3f}ms ({t_gdp_step_32/32:.1f}us/L) | 72L hc_read_norm={t_hc_read_72/1e3:.3f}ms",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 2. Dense FFN (4L) + Shared FFN (28L) + Router/Down/Up (28L) + DSA (8L)
    # ------------------------------------------------------------------
    dw1_loom, _, dw1_comp = build_cold_bf16_sweep_loom([(12288, 3072)], n_copies=4, kernel_name="nc16_tans_bf16_gemv_relu2")
    t_dw1_4, _ = _run_bench(dw1_loom, "@bench_bf16_sweep", batch_size=4, max_batches=12)

    dw2_loom = build_cold_bf16_zskip_loom(3072, 12288, n_copies=4, hc_combine=True)
    t_dw2_4, _ = _run_bench(dw2_loom, "@bench_bf16_zskip_sweep", batch_size=4, max_batches=12)

    sw1_base_loom, _, _ = build_cold_bf16_sweep_loom([(4096, 3072)], n_copies=10, kernel_name="nc16_tans_bf16_gemv")
    t_sw1_base_10, _ = _run_bench(sw1_base_loom, "@bench_bf16_sweep", batch_size=4, max_batches=12)
    t_sw1_base_28 = t_sw1_base_10 * (28.0 / 10.0)

    sw1_loom, _, sw1_comp = build_cold_bf16_ksplit_sweep_loom([(4096, 3072, 4)], n_copies=10, combine_mode="relu2")
    t_sw1_10, _ = _run_bench(sw1_loom, "@bench_bf16_ks_sweep", batch_size=4, max_batches=12)
    t_sw1_28 = t_sw1_10 * (28.0 / 10.0)

    sw2_loom = build_cold_bf16_zskip_loom(3072, 4096, n_copies=10, hc_combine=True)
    t_sw2_10, _ = _run_bench(sw2_loom, "@bench_bf16_zskip_sweep", batch_size=4, max_batches=12)
    t_sw2_28 = t_sw2_10 * (28.0 / 10.0)

    # 28L Router+Down: baseline (separate 512 + 768) vs fused K-split (1280x3072, ks=4 -> 80 WGs)
    rt_unfused_loom, _, _ = build_cold_bf16_sweep_loom([(512, 3072), (768, 3072)], n_copies=28, kernel_name="nc16_tans_bf16_gemv")
    t_rt_unfused_28, _ = _run_bench(rt_unfused_loom, "@bench_bf16_sweep", batch_size=4, max_batches=12)
    rt_fused_loom, _, rt_comp = build_cold_bf16_ksplit_sweep_loom([(1280, 3072, 4)], n_copies=28, combine_mode="linear")
    t_rt_fused_28, _ = _run_bench(rt_fused_loom, "@bench_bf16_ks_sweep", batch_size=4, max_batches=12)
    rup_base_loom, _, _ = build_cold_bf16_sweep_loom([(3072, 768)], n_copies=28, kernel_name="nc16_tans_bf16_gemv")
    t_rup_base_28, _ = _run_bench(rup_base_loom, "@bench_bf16_sweep", batch_size=4, max_batches=12)
    rup_loom, _, _ = build_cold_bf16_ksplit_sweep_loom([(3072, 768, 4)], n_copies=28, combine_mode="hc_write")
    t_rup_28, _ = _run_bench(rup_loom, "@bench_bf16_ks_sweep", batch_size=4, max_batches=12)

    # 8L DSA projections: baseline separate vs fused single (5248x3072, ks=4) + wo_hc (3072x4096, ks=4)
    dsa_unfused_loom, _, _ = build_cold_bf16_sweep_loom(
        [(4096, 3072), (256, 3072), (256, 3072), (128, 3072), (64, 3072), (512, 3072), (3072, 4096)],
        n_copies=8, kernel_name="nc16_tans_bf16_gemv",
    )
    t_dsa_proj_base_8, _ = _run_bench(dsa_unfused_loom, "@bench_bf16_sweep", batch_size=4, max_batches=12)
    dsa_fused_qkv_loom, _, _ = build_cold_bf16_ksplit_sweep_loom([(5248, 3072, 4)], n_copies=8, combine_mode="linear")
    t_dsa_qkv_8, _ = _run_bench(dsa_fused_qkv_loom, "@bench_bf16_ks_sweep", batch_size=4, max_batches=12)
    dsa_wo_loom, _, _ = build_cold_bf16_ksplit_sweep_loom([(3072, 4096, 4)], n_copies=8, combine_mode="hc_write")
    t_dsa_wo_8, _ = _run_bench(dsa_wo_loom, "@bench_bf16_ks_sweep", batch_size=4, max_batches=12)

    dsa_attn_loom = build_dsa_8l_and_router_28l_loom(seq_len=4096)
    t_dsa_attn_8, _ = _run_bench(dsa_attn_loom, "@bench_dsa_8l", batch_size=8, max_batches=16)
    t_route_28, _ = _run_bench(dsa_attn_loom, "@bench_router_28l", batch_size=16, max_batches=16)

    print(
        f"[2] 4L dense FFN: w1_relu2={t_dw1_4/1e3:.3f}ms, w2_zskip_hc={t_dw2_4/1e3:.3f}ms | "
        f"28L shared FFN: w1_relu2={t_sw1_28/1e3:.3f}ms, w2_zskip_hc={t_sw2_28/1e3:.3f}ms",
        flush=True,
    )
    print(
        f"    28L router+down: unfused={t_rt_unfused_28/1e3:.3f}ms -> fused={t_rt_fused_28/1e3:.3f}ms | "
        f"28L route_top10={t_route_28/1e3:.3f}ms | 28L routed_up_hc={t_rup_28/1e3:.3f}ms",
        flush=True,
    )
    print(
        f"    8L DSA: proj unfused={t_dsa_proj_base_8/1e3:.3f}ms -> fused={(t_dsa_qkv_8+t_dsa_wo_8)/1e3:.3f}ms | "
        f"8L FP8 idx(4K)+attn(top2048)={t_dsa_attn_8/1e3:.3f}ms ({t_dsa_attn_8/8:.1f}us/L)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 3. 28L Routed MoE MXFP4 (12 cold layers >= 180 MB >> 32 MB MALL!)
    # ------------------------------------------------------------------
    moe_loom, moe_w1_mb, moe_w2_mb = build_cold_moe_mxfp4_loom(n_layers_sweep=12)
    t_w1_base_12, _ = _run_bench(moe_loom, "@bench_moe_w1_base", batch_size=4, max_batches=12)
    t_w1_comp_12, _ = _run_bench(moe_loom, "@bench_moe_w1_compact", batch_size=4, max_batches=12)
    t_w2_base_12, _ = _run_bench(moe_loom, "@bench_moe_w2_raw_base", batch_size=4, max_batches=12)
    t_w2_comp_12, _ = _run_bench(moe_loom, "@bench_moe_w2_raw_compact", batch_size=4, max_batches=12)
    t_w1_base_28 = t_w1_base_12 * (28.0 / 12.0)
    t_w1_comp_28 = t_w1_comp_12 * (28.0 / 12.0)
    t_w2_base_28 = t_w2_base_12 * (28.0 / 12.0)
    t_w2_comp_28 = t_w2_comp_12 * (28.0 / 12.0)
    print(
        f"[3] 28L Routed MXFP4 (cold {moe_w1_mb/1e6:.0f}MB w1, {moe_w2_mb/1e6:.0f}MB w2): "
        f"w1_base={t_w1_base_28/1e3:.3f}ms ({t_w1_base_12/12:.1f}us/L) | "
        f"w1_compact={t_w1_comp_28/1e3:.3f}ms ({t_w1_comp_12/12:.1f}us/L) | "
        f"w2_raw_base={t_w2_base_28/1e3:.3f}ms ({t_w2_base_12/12:.1f}us/L) | "
        f"w2_raw_compact+rmsnorm={t_w2_comp_28/1e3:.3f}ms ({t_w2_comp_12/12:.1f}us/L)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 4. Exact Cauchy-Schwarz lm_head (262,144 x 3,072): Q4_G128 vs Q3_G64
    # ------------------------------------------------------------------
    lmh_q4_loom = build_lm_head_cs_bench_loom("q4", n_surv_sim=64)
    t_lmh_q4_scr, _ = _run_bench(lmh_q4_loom, "@bench_lmh_q4_screen", batch_size=4, max_batches=12)
    t_lmh_q4_full, _ = _run_bench(lmh_q4_loom, "@bench_lmh_q4_full", batch_size=4, max_batches=12)

    lmh_q3_loom = build_lm_head_cs_bench_loom("q3", n_surv_sim=64)
    t_lmh_q3_scr, _ = _run_bench(lmh_q3_loom, "@bench_lmh_q3_screen", batch_size=4, max_batches=12)
    t_lmh_q3_full, _ = _run_bench(lmh_q3_loom, "@bench_lmh_q3_full", batch_size=4, max_batches=12)
    print(
        f"[4] Exact CS lm_head (262144x3072): "
        f"Q4_G128 screen={t_lmh_q4_scr/1e3:.3f}ms full={t_lmh_q4_full/1e3:.3f}ms | "
        f"Q3_G64  screen={t_lmh_q3_scr/1e3:.3f}ms full={t_lmh_q3_full/1e3:.3f}ms",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 5. loom-main vs loom-0.3 comparison (read-only) on key hot kernels
    # ------------------------------------------------------------------
    print("[5] loom-main vs loom-0.3 (read-only) comparison:", flush=True)
    if LOOM_MAIN_BENCH.exists():
        m_gdp_3, _ = _run_bench(gdp_fused128_loom, "@bench_bf16_sweep", bench_bin=LOOM_MAIN_BENCH, batch_size=4, max_batches=12)
        m_w1_12, _ = _run_bench(moe_loom, "@bench_moe_w1_compact", bench_bin=LOOM_MAIN_BENCH, batch_size=4, max_batches=12)
        m_lmh_q3, _ = _run_bench(lmh_q3_loom, "@bench_lmh_q3_screen", bench_bin=LOOM_MAIN_BENCH, batch_size=4, max_batches=12)
        m_gdp_step, _ = _run_bench(gdp_step_loom, "@bench_gdp_32l", bench_bin=LOOM_MAIN_BENCH, batch_size=8, max_batches=16)
        print(
            f"    gdp_in_w128: loom-0.3={t_gdp_in_f128_1:.1f}us vs loom-main={m_gdp_3/3:.1f}us ({(m_gdp_3/3 - t_gdp_in_f128_1)/t_gdp_in_f128_1*100:+.1f}%)",
            flush=True,
        )
        print(
            f"    moe_w1_comp: loom-0.3={t_w1_comp_12/12:.1f}us vs loom-main={m_w1_12/12:.1f}us ({(m_w1_12/12 - t_w1_comp_12/12)/(t_w1_comp_12/12)*100:+.1f}%)",
            flush=True,
        )
        print(
            f"    lmh_q3_scr : loom-0.3={t_lmh_q3_scr/1e3:.3f}ms vs loom-main={m_lmh_q3/1e3:.3f}ms ({(m_lmh_q3 - t_lmh_q3_scr)/t_lmh_q3_scr*100:+.1f}%)",
            flush=True,
        )
        print(
            f"    gdp_step32 : loom-0.3={t_gdp_step_32/1e3:.3f}ms vs loom-main={m_gdp_step/1e3:.3f}ms ({(m_gdp_step - t_gdp_step_32)/t_gdp_step_32*100:+.1f}%)",
            flush=True,
        )
    else:
        print("    loom-main not found, skipped.", flush=True)

    # ------------------------------------------------------------------
    # 6. Full 72-Sublayer n=1 GPU Decode Summary (ms/tok & tok/s)
    # ------------------------------------------------------------------
    gdp_base_ms = (32.0 * t_gdp_in_base_1 + 32.0 * t_gdp_wo_base_1 + t_gdp_step_32) / 1e3
    gdp_hyper_ms = (32.0 * t_gdp_in_best_1 + 32.0 * t_gdp_wo_hc_1 + t_gdp_step_32) / 1e3
    dense_dsa_rt_base_ms = (
        t_dw1_4 + t_dw2_4 + t_sw1_base_28 + t_sw2_28 + t_rt_unfused_28 + t_route_28 + t_rup_base_28
        + t_dsa_proj_base_8 + t_dsa_attn_8 + t_hc_read_72
    ) / 1e3
    dense_dsa_rt_hyper_ms = (
        t_dw1_4 + t_dw2_4 + t_sw1_28 + t_sw2_28 + t_rt_fused_28 + t_route_28 + t_rup_28
        + t_dsa_qkv_8 + t_dsa_wo_8 + t_dsa_attn_8 + t_hc_read_72
    ) / 1e3
    moe_base_ms = (t_w1_base_28 + t_w2_base_28) / 1e3
    moe_hyper_ms = (min(t_w1_base_28, t_w1_comp_28) + min(t_w2_base_28, t_w2_comp_28)) / 1e3
    lmh_base_ms = t_lmh_q4_full / 1e3
    lmh_hyper_ms = t_lmh_q3_full / 1e3

    tot_base_ms = gdp_base_ms + dense_dsa_rt_base_ms + moe_base_ms + lmh_base_ms
    tot_hyper_ms = gdp_hyper_ms + dense_dsa_rt_hyper_ms + moe_hyper_ms + lmh_hyper_ms

    print("\n=== 72-SUBLAYER COLD-DRAM GPU DECODE BUDGET (n=1, gfx1151, DPM=auto) ===", flush=True)
    print(f"  32L GDP (proj + wo + step)  : {gdp_base_ms:6.3f} ms -> {gdp_hyper_ms:6.3f} ms", flush=True)
    print(f"  Dense + Shared + DSA + Rtr  : {dense_dsa_rt_base_ms:6.3f} ms -> {dense_dsa_rt_hyper_ms:6.3f} ms", flush=True)
    print(f"  28L Routed MoE (w1 + w2)    : {moe_base_ms:6.3f} ms -> {moe_hyper_ms:6.3f} ms", flush=True)
    print(f"  Exact CS lm_head (262K)     : {lmh_base_ms:6.3f} ms -> {lmh_hyper_ms:6.3f} ms", flush=True)
    print(f"  ------------------------------------------------------------------", flush=True)
    print(f"  TOTAL 72L GPU DECODE        : {tot_base_ms:6.3f} ms ({1000.0/tot_base_ms:5.2f} tok/s) -> {tot_hyper_ms:6.3f} ms ({1000.0/tot_hyper_ms:5.2f} tok/s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
