# XDNA2 AIE2P Kernel Optimization Report (`perf/npu-kernel-opt`)

## Executive Summary

Shipped verified, bit-exact AIE2P kernel optimizations across all three hot kernels (`gen_gdp_fast32.py` + `gen_gdp_fast24.py`, `gen_4k_w2_2pass_fast.py`, `gen_4k_dense_sparse.py`) on `/dev/accel/accel0` (`xdna://0?columns=8`, `0` spills, `0` hazards, `0` GPU touch, `0 B` CPU weight touch), pushing clean-silicon (`gpu_busy=0%`) 72L `B=32768` prefill to:

- **Warm `B=32768` (`k3584+p256`)**: `2,864.1 -> 2,962.2 tok/s` (`349.1 -> 337.6 us/tok`, **`+3.43%`**; `dense=164.4 us [43.0 TF]`, `sp2p=42.9 us [64.7 TF]`, `gdp=46.5 us [-15.0%]`)
- **Warm `B=32768` (`k4096+p256`)**: `2,824.2 -> 2,923.2 tok/s` (`354.1 -> 342.1 us/tok`, **`+3.51%`**; `dense=164.3 us [43.0 TF]`, `sp2p=47.6 us [58.2 TF]`, `gdp=46.5 us [-15.0%]`)
- **Cold `B=32768` (`10,686` slabs = `35.72 GB` SN5000S `O_DIRECT`)**:
  - `k3584+p256`: `2,453.1 -> 2,524.0 tok/s` (**`12.983s` TTFT**, `5.35 GB/s` NVMe, `+70.9 tok/s`)
  - `k4096+p256`: `2,423.2 -> 2,492.9 tok/s` (**`13.144s` TTFT**, `5.35 GB/s` NVMe, `+69.7 tok/s`)

### Honest Target Assessment vs Measured Hardware Ceilings
- **32L GDP (`54.7 -> 46.5 us/tok`, `-15.0%`, target `<=45 us/tok`)**: Double-buffered Producer handoff (`cap=2` on `%hoch`, `65,408 / 65,536 B` SRAM) + 16-step continuous-FIFO `s+2`-pipelined K=128 MMAs (`c5_mma128_fused_low`, `mma_2x2_k128_bf16`) + interleaved `vsum64_pair_f32_low` + split `vlda`/`vldb` loads cut 32L GDP by `8.2 us/tok` (`-15.0%`) with `1.0000000` parity vs `fd51d52`. Remaining `1.5 us/tok` gap to `45.0 us/tok` is balanced Producer (`~3.0 ms`) and Consumer (`~3.0 ms`) compute under AIE2P's 8-register `mexa` limit (preloading 6 `U` + 6 `K` registers in `s_decay` overflowed `mexa` and regressed `+5.6%`).
- **Fused 2-Pass Sparse `w2` (`44.7 -> 42.9 us/tok` [`64.7 TF`] / `49.8 -> 47.6 us/tok` [`58.2 TF`], target `<35/38 us/tok`)**: Reordering Core SRAM from `al, bl, cl` to `al, cl, bl` with `align(4096)` on `bl` (separating `al[1]` and `bl[0]` in Bank 2) + split `vlda`/`vldb` in `v3_copy_c` + unrolled `gi = 0..2` gained `+2.5 to +2.7 TF` (`-4.0% to -4.4%` in 72L, `-8.9% to -11.4%` standalone). Half-compute ablation (`w_full=3.337 ms` vs `w_half=2.774 ms`) proved `83%` of runtime is MemTile/Shim DMA (`29.25 MB/half` B replay + `21.63 MB/row` A ingress), bounding further VLIW-only gains.
- **Dense GEMM (`166.0 -> 164.3 us/tok` [`43.0 TF`], target `<135 us/tok`)**: Live silicon ablations proved two fundamental hardware mechanisms behind the `#989` gap:
  1. **AIE2P Core SRAM has 4 contiguous 16 KiB banks** (`0x0000`, `0x4000`, `0x8000`, `0xC000`): pure-SRAM offset sweep jumped from `32.42 TF` (same bank `b=0`) to `42.64 TF` (`b=18432`, Bank 1 conflict) to **`45.80 TF`** (`b=32768`, disjoint Bank 2, **`+7.4%`**), with identical timing on 1, 8, and 32 active cores (`0%` multi-core clock throttling).
  2. **Full-DMA `m2_k512` is gated by `B` MemTile->Core replay (`4.434 ms` zero-compute floor)**: zero-compute ablations proved `d_zero_comp = 4.434 ms` (`56.62 MB/half` B replay @ `~12.8 GB/s`), and halving `B` (`N=512` or `K=1536`) cut zero-compute DMA to `2.299-2.875 ms`. Larger `m_blk=3,4` (`k_blk=384,512`) dropped `a_core_cap` from `2 -> 1` (`26-29 TF`), `k_blk=256` exceeded MemTile's 48 BD limit (`XDNA/051`), and `m4_k192_spr2` (`a=2,b=2`, 100% bank-disjoint) hit `32.22 TF` due to `k_steps=24` C load/store overhead. On `m2_k512`, unrolling `gi=0..3`, disabling `cont_a_fifo` on `mmul` (`587 -> 579` pkts), splitting `vlda`/`vldb` in `v3_copy_c`, and delaying `cch` reserve after `ach`/`srch` acquire yielded `-1.7 us/tok` (`42.6 -> 43.0 TF`) in 72L.

---

## Live Clean-Silicon Interleaved A/B (`gpu_busy=0%`, `B=32768`, `results/npu_kernel_opt_live.json`)

| Mode | Variant | Warm `tok/s` (`us/tok`) | Dense (`us/tok` / `TF`) | Sparse 2-Pass (`us/tok` / `TF`) | 32L GDP (`us/tok`) | Cold `tok/s` (`TTFT`, `NVMe GB/s`) |
|---|---|---:|---:|---:|---:|---:|
| `k3584+p256` | `fd51d52` Base | `2,864.1` (`349.1`) | `166.0` (`42.6 TF`) | `44.7` (`62.0 TF`) | `54.7` | `2,453.1` (`13.358s`) |
| **`k3584+p256`** | **`perf/npu-kernel-opt`** | **`2,962.2` (`337.6`, `+3.43%`)** | **`164.4` (`43.0 TF`)** | **`42.9` (`64.7 TF`)** | **`46.5` (`-15.0%`)** | **`2,524.0` (`12.983s`, `5.35 GB/s`)** |
| `k4096+p256` | `fd51d52` Base | `2,824.2` (`354.1`) | `166.0` (`42.6 TF`) | `49.8` (`55.7 TF`) | `54.7` | `2,423.2` |
| **`k4096+p256`** | **`perf/npu-kernel-opt`** | **`2,923.2` (`342.1`, `+3.51%`)** | **`164.3` (`43.0 TF`)** | **`47.6` (`58.2 TF`)** | **`46.5` (`-15.0%`)** | **`2,492.9` (`13.144s`, `5.35 GB/s`)** |

---

## Verification & Redline Compliance

- `loom-compile`: all 15 rebuilt `.xdna` kernels (`4` dense + `1` w2 + `8` fused 2-pass w2 + `2` GDP) compiled with **`0` spills, `0` hazards**.
- `tests/test_npu_4k_fuse.py`: **8/8 PASS** (`dense cos0=0.999957`, `2pass_cos=0.999994`, `gdp y_cos=0.999081 S_cos=0.999049`, `B=4096` E2E `2,738.1 tok/s`, `kfd_fds=0`, `render_fds=0`, `hip_maps=0`, `peak_rss=1,179.8 MiB`, `cpu_wt=0 B`, `gpu_busy=0%`).
- `tests/test_npu_100tf_mxfp4.py`: **6/6 PASS** (`k4096+p256 cos_dq=0.9999933`, `k3584+p256 cos_dq=0.9999940`, `p2_out=0.0`, `kfd_fds=0`, `render_fds=0`, `peak_rss=1,598.1 MiB <= 2,048 MiB`).
- Clean-silicon 72L benchmark redlines: `kfd_fds=0`, `render_fds=0`, `cpu_wt_touched=0 B`, `peak_rss=43.7 MiB <= 2,048 MiB`, `gpu_busy=0%`.
