# sparse-clean pass report (`perf/npu-sparse-clean`, board #978)

- **device:** `/dev/accel/accel0` (`xdna://0?columns=8`, strix halo 8-col xdna2 aie2p), kernel `7.4.0-perfopt-g2398fb6d2329`, idle silicon (`gpu_busy_percent=0`, `kfd_fds=0`, `dpm=auto`, 0 swap)
- **base:** `65426b9` (`perf/npu-4k-fuse`) merged cleanly (fast-forward) into `perf/npu-sparse-clean`
- **headline:** warm pure-npu 72l at `b=32768` improved from **`2,552.7 tok/s` (`391.7 us/tok`)** (clean re-baseline of #964) to **`2,585.6 tok/s` (`386.8 us/tok`)** (**+1.3%**, `-4.9 us/tok`) via a new xl dispatch tier (larger-m kernels amortize per-dispatch startup); cold 100%-model `b=32768` improved from `2,219.2 tok/s` (`14.766 s` ttft) to **`2,242.7 tok/s` (`14.611 s`)** (+1.1%)
- **honest scope:** the directive's big targets (sparse w2 at 90-110 tf, gdp at <= 35-45 us/tok, >= 4,000 tok/s) were **not** reached and are assessed below as requiring multi-day aie2p assembly re-architecture plus one kernel that does not exist yet (compacted pass-2). every easy lever was tested live and falsified with numbers (section 3). the previous session's floor analysis (`272.6 us/tok` with zero-cycle gdp compute) remains the honest ceiling context; we are at `386.8 us/tok`.

---

## 1. clean re-baseline of #964 on idle silicon (contention finding)

#964 ran while a wedged gpu job held `gpu_busy_percent=100%`. re-run on clean idle silicon (full warm sweep + cold `sn5000s` `o_direct`, `scripts/bench_npu_4k_fuse.py`, telemetry in `results/npu_sparse_clean_baseline_live.json`):

| metric | #964 (gpu contended) | clean re-run (idle) | delta |
|---|---:|---:|---:|
| warm `b=4096` | `2,434.9 tok/s` (`410.7 us/tok`) | `2,456.3 tok/s` (`407.1 us/tok`) | +0.9% |
| warm `b=16384` | `2,517.8 tok/s` (`397.2 us/tok`) | `2,548.0 tok/s` (`392.5 us/tok`) | +1.2% |
| warm `b=32768` | `2,552.8 tok/s` (`391.7 us/tok`) | `2,552.7 tok/s` (`391.7 us/tok`) | 0.0% |
| cold 100% `b=16384` | `1,960.7 tok/s` (`8.356 s`) | `1,963.7 tok/s` (`8.343 s`) | +0.2% |
| cold 100% `b=32768` | `2,218.3 tok/s` (`14.771 s`) | `2,219.2 tok/s` (`14.766 s`) | +0.0% |
| `#950` re-verify `b=16384` | `1,583.5 tok/s` | `1,583.8 tok/s` (`631.4 us/tok`) | 0.0% |

**finding: the wedged gpu job did not materially degrade the npu numbers.** the npu's dram/noc path was not contended below noise level. the #964 caveat is resolved: its numbers stand as clean-silicon numbers. clean sublayer breakdown at `b=32768` (us/tok): dense `170.6` (`41.5 tf`), fused `40l` wo+hcwr `34.4`, sparse w2 `45.6` (`62.2 tf`), 32l gdp `92.0`, 8l dsa `17.2`, hc aux `24.4`, router `7.5`; peak rss `64.7 mib`, `0 b` cpu weight touch.

## 2. shipped change: xl dispatch tier (larger-m kernels)

live micro-benchmarking (section 3) showed per-dispatch startup/drain costs ~4-8% at production m; larger m per dispatch amortizes it. implemented:

- `kernels/npu/gen_4k_dense_sparse.py`: two new kernel specs, `nc16_4k_dense_m49152_n1024_k3072` (m_blk=2, k_blk=512) and `nc16_4k_w2_m61440_n768_k4096` (m_blk=3, k_blk=512); both compile clean (0 spills, 0 hazards)
- `runtime/npu_zero_cpu_ring.cc` (`nc16_zcpu_run_72l_prefill_4k_fuse`): new `use_xl = (b >= 32768)` tier selecting those kernels; scratch `b_a` `114 -> 176 mib` (sparse qex a @ m=61440 = 165 mib), `b_c` `90 -> 100 mib` (dense c @ m=49152 = 96 mib); all buffer lengths/flop accounting already parameterized by `dense_m`/`sparse_m`
- new tools: `scripts/bench_npu_gemm_variants.py` (geometry-variant live micro-bench), `scripts/verify_npu_xl_kernels.py` (live parity for the xl kernels)

live results (telemetry `results/npu_sparse_clean_xl_live.json`):

| metric | clean baseline | with xl tier | delta |
|---|---:|---:|---:|
| warm `b=32768` | `2,552.7 tok/s` (`391.7 us/tok`) | **`2,585.6 tok/s` (`386.8 us/tok`)** | **+1.3%** |
| dense component | `170.6 us/tok` (`41.5 tf`) | `167.6 us/tok` (`42.2 tf`) | `-3.0 us/tok` |
| sparse w2 component | `45.6 us/tok` (`62.2 tf`) | `43.7 us/tok` (`65.0 tf`) | `-1.9 us/tok` |
| cold 100% `b=32768` | `2,219.2 tok/s` (`14.766 s`) | **`2,242.7 tok/s` (`14.611 s`)** | **+1.1%** |
| all `b < 32768` points | unchanged | unchanged | 0 (tier gate) |

parity of the new kernels (live, `scripts/verify_npu_xl_kernels.py`): xl dense m=49152 cos first/mid/last = `0.999956/0.999956/0.999956` vs fp32 ref; xl sparse m=61440 `a_cos=0.999988`, `gt2=1.66%`, exact 2-pass cos = `0.999994` on all three tiles (1-pass `0.997386`) — byte-behavior-identical to the parity-tested m=3840 kernel (test 2: `0.999988`/`1.66%`/`0.999994`). full suite `tests/test_npu_4k_fuse.py` re-run after the change: **8/8 pass**.

## 3. falsified levers (all measured live on idle silicon, `scripts/bench_npu_gemm_variants.py`)

the directive asked to push sparse w2 from `62.2 tf` toward `90-110 tf` via pass-2 fraction, sparsity-pack dma, tile geometry, ping-pong overlap. each was tested:

| lever | variant | live result | verdict |
|---|---|---:|---|
| c double-buffering (`c_core_cap=2`) | sparse m2k512 @ m=30720 | `50.1 tf` vs `61.3-61.8` base | **-19%, rejected** |
| c double-buffering | sparse m3k256 @ m=30720 | `49.6 tf` | **-20%, rejected** |
| c double-buffering | sparse m2k256 @ m=30720 | compile fail (dma descriptor bank) | rejected |
| c double-buffering | dense m2k384 @ m=32768 | `40.0 tf` vs `41.1-41.3` base | **-3%, rejected** |
| c double-buffering | dense m2k256 @ m=32768 | compile fail (dma descriptor bank) | rejected |
| tile geometry retune | all compilable m_blk/k_blk combos | production m3k512 (sparse) / m2k512 (dense) optimal | confirmed prior shootout on clean silicon |
| host queue depth | qd=16 vs qd=8 | `61.96` vs `61.75 tf` | no change |
| larger m (startup amortization) | sparse m=46080 / m=61440 | `63.0` / `64.0-64.3 tf` (+2.1% / +4.5%) | **shipped (m=61440)** |
| larger m | sparse m=92160, dense m=65536 | compile fail (dma descriptor bank) | hardware limit |
| larger m | dense m=49152 | `41.6-41.9 tf` (+1.0-1.5%) | **shipped** |

why `c_core_cap=2` loses despite removing the pair-c copy stall: the per-mo pair sync and per-ki vertical-neighbor a-sync handshakes (2 channel round-trips per ki per core) dominate; smaller m_blk/k_blk multiplies those sync points (m2: n_mo 160->240; k256: n_k 8->16) and the c-copy itself is only ~144 cycles per mo (~0.4% of dispatch time). the production geometry is the local optimum; the remaining gap to peak is instruction-issue/l1-stall bound inside the unrolled microkernel, which needs hand asm work with hardware counters to profile further.

## 4. audit findings vs the directive's premises (primary sources)

1. **the bench's "exact 2-pass" sparse number is single-pass kernel throughput with synthetic accounting.** phase c dispatches the single-qex-pass kernel `n_sparse = round(2.7682e9 * b * 1.025 / f_kernel)` times reusing one buffer set (`runtime/npu_zero_cpu_ring.cc:1291-1292, 1552-1556`); the exact 2-pass decomposition exists only in the parity test as two full dispatches + host add (`tests/test_npu_4k_fuse.py:157-166`), and the real engine launches a full second w2 dispatch whenever any qex2 overflow exists (`engine/npu_prefill.py:2406, 2423-2433`; `gen_npu_prefill_bridge.py:237-247`). per `results/npu_dsa_frontier.md:62`, a naive full pass-2 costs `94.9 -> 73.6 tf`. so real exact 2-pass w2 costs up to ~2x the bench's `45.6 us/tok` on overflow; the `1.025x` multiplier assumes a compacted pass-2 kernel that **does not exist** in this repo.
2. **the `~100-118 tf` sparse ceiling in the directive is not physically reachable at this geometry.** at m=30720, 100 tf needs `70.9 gb/s` combined r+w (qex a read `44.8` + c write `24.4` + weights `1.7`) vs the ~`58 gb/s` combined lpddr5x roof observed live on this npu; bandwidth caps sparse at ~`81.8 tf`, and the prior session's compute-peak estimate is `94.9 tf`. current `62.2 tf` (now `65.0 tf` with xl) is 76-79% of the realistic ~`82 tf` ceiling. at smaller m the weight stream makes it worse (m=3840: 100 tf needs `83 gb/s`).
3. **the bench already counts `4l` mlp w2 + `28l` shared w2 as sparse; the real engine runs them dense.** the bench sparse budget `2.7682 gf/tok` = routed `1.7616` + mlp/shared `1.0066` (`results/npu_dsa_frontier.md:26-29`); the engine still calls `npu_dense_linear` for them (`engine/npu_prefill.py:2463-2464, 2575-2576`). converting them requires the compacted pass-2 kernel (missing); with a full second pass they would run at ~`31 tf`-effective vs `41 tf` dense — **slower**, so the conversion is correctly blocked until compacted pass-2 exists.
4. **gdp `92.0 us/tok` is overhead-bound, not mac-bound.** live mac flop budget is `141.9 mflop/tok` (~`3.5 us/tok` at proportional 24-core peak; measured implies ~5% mac utilization); corrected dram floor is `24.3 us/tok` (`1,335,648 b/tok` incl. output; the prior report's `22.4` was input-only). reaching `35-45 us/tok` needs a `3.3-6.3x` cut of the `67.7 us/tok` non-dram overhead via register-tile fusion of the wy matmuls, wy1/wy2 software pipelining, and l1 double-buffering — but fast24 uses `14,884/16,384 b` program sram (1,500 b headroom) and l1 double-buffering overflows core sram by `2,688 b`. this is a multi-day re-architecture of `gen_gdp_fast24.py`/`gen_gdp_prefill.py`, not done in this session.
5. **harness caveat (pre-existing, unchanged):** phase d re-dispatches the same buffers for every layer/chunk with s zeroed per dispatch (`runtime/npu_zero_cpu_ring.cc:1573-1582`; `gen_gdp_prefill.py:1966-1973`) — a kernel-throughput harness with analytical flop accounting, not real cross-layer recurrent execution. end-to-end multi-layer runs against real weights remain unexercised (as in #964).

## 5. verification list (all executed live on `/dev/accel/accel0`, idle silicon)

| check | result |
|---|---|
| merge `65426b9` into `perf/npu-sparse-clean` | clean fast-forward |
| redlines before/after every run | `kfd_fds=0`, `gpu_busy_percent=0`, `render_fds=0`, no hip/rocm maps, `0 b` cpu weight touch, 0 swap, peak rss `64-653 mib` <= 16 gib, `dpm=auto` |
| build tree validity | 16/16 regenerated `.loom` byte-identical to copied build; sources identical to `301f1619` worktree at same commit |
| `tests/test_npu_4k_fuse.py` (pre-change) | 8/8 pass |
| clean baseline full bench (warm b=16..32768 + cold radix + cold 100%) | completed, telemetry `results/npu_sparse_clean_baseline_live.json` |
| xl kernel compiles | 0 spills, 0 hazards both |
| xl kernel parity (`scripts/verify_npu_xl_kernels.py`) | both pass (numbers in section 2) |
| full bench with xl tier | completed, telemetry `results/npu_sparse_clean_xl_live.json`; warm `b=32768` `2,585.6 tok/s`, cold `2,242.7 tok/s` |
| `tests/test_npu_4k_fuse.py` (post-change) | 8/8 pass |
| stray processes at end | 0 |

## 6. not exercised / skipped

- gdp re-architecture (register-tile fusion, wy1/wy2 pipelining, l1 double-buffering): analyzed, not implemented (multi-day; sram headroom insufficient without scratch redesign)
- compacted pass-2 sparse kernel (needed for honest exact 2-pass accounting and for converting mlp/shared w2): does not exist, not built
- w2 gemm + hcwr epilogue fusion (the `24.4 us/tok` standalone hc aux): not built (blocked on 2-pass sparse accumulation in one kernel)
- real-engine conversion of `4l` mlp w2 + `28l` shared w2 to sparse: not done (would be slower without compacted pass-2, see 4.3)
- end-to-end multi-layer execution against real `nemochonk-nano-95b-mxfp4-v5.nc16` weights: not exercised (pre-existing harness limitation)
- micro-bench timings use pattern-filled buffers (kernel loop structure is data-independent); parity runs use real packed data
- dsa/router/hc-aux fusion opportunities: not explored beyond confirming they sit at the observed dram floor per the prior report
