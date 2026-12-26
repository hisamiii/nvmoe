# NPU GDP Crush Report (perf/npu-gdp-crush)

## summary

the directive's target of cutting 32L GDP from 92.0 us/tok toward 30-45 us/tok was **not reached**. gdp remains at **92.0 us/tok**. warm 72L pure-NPU at B=32768 is **2,584.3 tok/s** (386.9 us/tok), within noise of the 2,583.6 tok/s baseline. this session produced a thorough kernel analysis, a rapid-iteration microbenchmark infrastructure, and two falsified optimization attempts with compile-time and live benchmark evidence. no performance regression was introduced.

## (a) primary metric delta vs baseline

| metric | baseline (5134e7d) | this session | delta |
|---|---|---|---|
| warm B=32768 tok/s | 2,583.6 | 2,584.3 | +0.03% (noise) |
| warm B=32768 us/tok | 387.1 | 386.9 | -0.2 (noise) |
| 32L GDP us/tok | 92.0 | 92.0 | 0 |
| cold B=32768 tok/s | 2,243.8 | 2,244.2 | +0.02% (noise) |
| cold B=32768 TTFT | 14.604s | 14.601s | -3ms (noise) |
| program SRAM per core | 14,884 B | 14,884 B | 0 |
| core SRAM per core | 61,824 B | 61,824 B | 0 |

## (b) live sanity

- gpu_busy=0%, kfd_fds=0, render_fds=0, hip_maps=0 (verified before and after every run)
- peak rss=63.6 MiB (limit 2.0 GiB), 0 B CPU weight touch, 0 swap
- stray procs=0 (verified after all benchmarks)
- accel0 exclusive access confirmed via `fuser` before every live run
- dense 42.1 TF, sparse 65.0 TF (both match prior session within noise)

## (c) what was tried and falsified

### attempt 1: WY1 A/QK epilogue gen-time specialization

**hypothesis:** the 4-level nested loop (bi/bj/sr/sc) with runtime scalar predicates (do_qk, do_a, do_any, scf.select chains) in `gdp_wy_part1` costs significant per-chunk overhead. fully unrolling at generate time should eliminate ~180 scalar predicate ops per chunk.

**implementation:** replaced the nested `scf.for` loops with 3 direct MMA calls + 9 straight-line block epilogues, all indices as compile-time constants. added %c5, %c13, %c14 index constants.

**compile result:** 15,588 B code (+704 B vs 14,884 B baseline), 3,806 static instructions (+146), 0 spills, 0 hazards. scalar_alu decreased 1,116->1,092 (-24), branch decreased 125->116 (-9), matrix increased 120->143 (+23).

**live result:** median dispatch time 8,280 us vs 7,998 us baseline (**+3.5% slower**). min time 7,758 us vs 7,829 us (-0.9%).

**verdict: falsified.** the unrolled version has worse instruction cache behavior and the compiler scheduler handles the compact loop better than long straight-line code. the predicate network was not the bottleneck. reverted.

### attempt 2: inv19 table decode -> constant-offset direct calls

**hypothesis:** the 19-entry inv19 table decode (6 shift+and pairs + 5 offset computations per entry, ~17 scalar ops + 1 table load per iteration x 19 iterations) can be replaced with precomputed constant offsets.

**implementation:** decoded the table at generate time, emitted 19 direct `mmul_8x8_post_low` calls with shared constant declarations (21 unique values).

**compile result:** 16,690 B code (**+1,806 B, exceeds 16,384 B limit by 306 B**). compile failed with XDNA/058.

**verdict: falsified by compile.** the 19 straight-line invokes + 21 constant declarations cost more program SRAM than the loop + decode logic saves. the original table-driven approach is more code-size-efficient. reverted.

### attempt 3: dead code removal

**implementation:** removed the unused `vtrans_8x8_bf16` inline function (defined but never called).

**compile result:** 14,884 B code (unchanged). the compiler already dead-code-eliminates unused inline functions.

**verdict: code-size neutral, performance neutral.** kept as a cleanliness improvement. all 8 parity tests pass.

## kernel analysis findings

### architecture

- 24 compute cores (8 columns x 3 rows), 1 attention head per core, 0% K/Q duplication
- per-core SRAM: S[128,64] BF16 state (16,384 B) + scratch (36,992 B) + input packet (6,400 B) + output packet (2,048 B) = 61,824 B / 65,536 B (3,712 B free)
- per-core program SRAM: 14,884 B / 16,384 B (1,500 B headroom)
- chunk size C=8 tokens, T=24 (3 groups of 8), L=2048 -> 256 chunks per dispatch

### instruction mix (per core, static)

| category | count | % of total |
|---|---|---|
| descriptor | 2,307 | 63.0% |
| scalar_alu | 1,116 | 30.5% |
| register_move | 1,018 | 27.8% |
| vector_alu | 711 | 19.4% |
| local_memory | 480 | 13.1% |
| conversion | 202 | 5.5% |
| **matrix (MMA)** | **120** | **3.3%** |
| branch | 125 | 3.4% |
| total | 3,660 | 100% |

the kernel is heavily instruction-throughput-bound: only 3.3% of static instructions are MMA operations. the bulk is address computation (descriptors), scalar indexing, and data movement.

### where the 67.7 us/tok non-DRAM overhead goes

per the live phase profile from #978: Stage 1 + WY1 accounts for 69.2% (6.73 ms/L), WY2 for 30.8% (2.99 ms/L). code-level contributors identified:

1. **serial reduction chains**: 32x L2 norm + 8x GroupRMSNorm per chunk, each a 68-instruction noinline `vsum64_f32_low` dependency chain ending in scalar `rsqrtf`. these are latency-bound and cannot be pipelined across iterations due to the noinline call barrier.
2. **small MMA calls with SRAM round-trips**: `mma_2x2_k128_bf16` called 3x in WY1 + 8x in WY2 per chunk, each reloading operands through load FIFOs and writing BF16 results back to scratch.
3. **repeated format conversion**: K/Q/V/M/U/S repeatedly extracted, transposed, converted BF16->FP32->BF16ebs8, and packed across `pack_kq_pair_low`, `extract_vt_kt_pack_low`, `scale_trans_6blks_pack_low`, `pack_8blks_bf16_to_bfp8_n`.
4. **WY1->WY2 strict serialization**: meta -> all WY1 -> all WY2, no overlap.
5. **single input buffer**: only one 6,400 B core-local input packet with FIFO capacity 1, blocking `channel.acquire` per 4-token prep. double-buffering needs +6,400 B but only 3,712 B is free (2,688 B overflow, matching #978's finding).
6. **serialized Shim DMA waits**: ingress/egress do async copy + immediate `kernel.async.wait {newer_groups = 0}` per packet.

### why the optimizations failed

- **program SRAM wall**: 1,500 B headroom is insufficient for any meaningful unrolling or specialization. both attempts increased code size beyond what the performance gain could justify.
- **compiler scheduler**: the loom compiler's scheduler produces better results from compact loops than from long straight-line unrolled code, likely due to instruction cache and register pressure effects.
- **distributed bottleneck**: the 67.7 us/tok overhead is spread across many small contributors (reductions, format conversions, MMA round-trips, DMA waits) rather than concentrated in any single hot spot. eliminating one contributor (e.g. scalar predicates) has negligible impact.

### what would actually be needed (multi-day re-architecture)

1. **inline `vsum64_f32_low`** at call sites to eliminate the noinline call barrier, enabling the compiler to pipeline independent reduction chains. costs ~68 instructions x call sites in program SRAM.
2. **fuse MMA + epilogue** to keep accumulators in registers across the MMA->scale->mask->store chain, eliminating SRAM round-trips. requires register tile redesign.
3. **scratch compaction** to free 2,688 B for input double-buffering: alias the 9,216 B `sbfp` region with `m_buf`/`work_buf` during non-overlapping phases.
4. **convert large unrolled low-IR helpers to hardware loops** (`conv1d_silu_4tok_low` 4-token unroll, `pack_kq_pair_low` 2-half unroll, `extract_vt_kt_pack_low` 3-MB unroll, `scale_trans_6blks_pack_low` 6-block unroll) to bank 3-6 KB of program SRAM, then spend it on the above.
5. **non-blocking DMA ring**: replace per-packet `kernel.async.wait` with a small ring of outstanding groups.

## infrastructure delivered

- `scripts/bench_gdp_micro.py`: focused GDP kernel microbenchmark for rapid iterate-and-verify. times single dispatch and N-layer dispatch loop directly on /dev/accel/accel0. supports --elf, --seq-len, --iters, --layers flags.
- `results/npu_gdp_crush_baseline_live.json`: full baseline telemetry saved before any modifications.
- `results/npu_gdp_crush_baseline_bench.log`: complete baseline benchmark log.

## verification

- compile: 0 spills, 0 hazards (both L=512 and L=2048)
- parity: all 8/8 tests in `tests/test_npu_4k_fuse.py` pass (y_cos=0.999104, S_cos=0.999083 for GDP test 6)
- full 72L warm bench: B=4096/16384/32768 all within noise of baseline
- full 72L cold bench: B=4096/16384/32768 all within noise of baseline
- redlines: kfd_fds=0, render_fds=0, gpu_busy=0%, peak_rss=63.6 MiB, 0 B CPU weight touch

## not exercised

- L1 double-buffering (blocked on 2,688 B scratch compaction, not attempted)
- WY1/WY2 register-tile fusion (requires multi-day redesign)
- w2 + HC-wr epilogue fusion (blocked on 2-pass sparse accumulation in one kernel)
- reduction chain inlining/pipelining (blocked on program SRAM)
- hardware loop conversion of low-IR helpers (complex FIFO dependency chains, not attempted)
- end-to-end multi-layer runs against real weights (pre-existing harness limitation, unchanged)
