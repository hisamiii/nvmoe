# forensic disassembly hunt 13: xdna2 aie2p dense gemm, 2:4 sparse moe, gdp & dsa prefill vliw autopsy

worker: `nemochonk-dissect13-npu-gemm-isa` (seimei dispatch)
target commit: `f59f5a1` (all sources extracted via `git show`, byte-verified)
host: flowz13 (rog flow z13, gentoo/openrc, ryzen ai max+ 395, xdna2 aie2p 8 col x 32 tile @ 1.80 ghz)
method: pure forensics, cpu-only. no tracked repo file edited, no `git commit`/`git checkout` run. the only repo write is this report (`results/` is untracked).

## 0. environment and compliance

- every compile and generator run: `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 nice -n 19`, sequential, one file at a time. `/dev/kfd` and `/dev/accel/accel0` never opened (existence checked only via `ls`).
- scratch: `/tmp/dissect_v6/13/` only (`src/`, `gen/`, `gen4k/`, `out/`, `summ/`, `docs/`).
- toolchain: loom-main `/home/q/Development/Scratch/loom-main/build/loom/src/loom/tools/loom-compile/loom-compile`, target `--target=amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11` (bare `amd.xdna.aie2p` is rejected: "must use family:selector syntax"), `--format` default elf, `--compile-report={details,summary}` + `--compile-report-output=`. this is the binary `engine/npu_prefill.py` and the repo tests invoke (hunt 08 section 0).
- rss discipline: process-tree VmRSS sampler every 50 ms, kill at 614,400 KiB (0.6 GiB). a `ulimit -v` cap was rejected by hunt 05 (spurious allocator failures); the sampler is the enforcement. all completed compiles peaked <= 591,964 KiB; three details-mode attempts exceeded the cap and were killed by the sampler (enforcement verified working): sparse_w2 616,580, moe_prefill 625,760, k4k_w2_2pass_m61440 626,012 KiB.
- reproducibility: my details reports for dense_bfp16, gdp_prefill, gemm_bfp16, moe_2pass are **byte-identical** (`cmp`) to hunt 05's `/tmp/dissect_v6/05/out2/` reports and the `.xdna` artifacts match too. the compiler is deterministic; hunt 05's table 3.1 numbers all reproduce exactly in this hunt's extractions.

## 1. compile campaign (13 compiles, all rc=0 in their final mode)

| # | kernel | origin (generator at f59f5a1) | path | mode obtained | peak rss KiB |
|---|---|---|---|---|---|
| 1 | `nc16_npu_sparse_w2.loom` (@nc16_sparse_w2_32core, .loom:5097) | `gen_npu_kernels.py:585` | checked-in | summary (details cap-killed 616,580) | 248,348 |
| 2 | `nc16_npu_moe_prefill.loom` (@nc16_moe_w1_act_pack_32core :1891 + @nc16_moe_w2_sparse_32core :3375) | `gen_moe_prefill.py:921` | checked-in (python engine) | summary (details cap-killed 625,760) | 255,624 |
| 3 | `nc16_npu_dsa_prefill.loom` (@nc16_dsa_attn_32core :1191 + @nc16_dsa_indexer_32core :8683) | `gen_dsa_prefill.py:1364` | checked-in | details | 562,504 |
| 4 | `nc16_npu_dense_bfp16.loom` (@nc16_dense_bfp16_32core :3361) | `gen_npu_kernels.py:584` | checked-in | details | 529,136 |
| 5 | `nc16_npu_gdp_prefill.loom` (@nc16_gdp_fused_24core :1611) | `gen_gdp_prefill.py:2049` | checked-in | details | 484,232 |
| 6 | `nc16_npu_w2_sparse_m1024_n768.loom` (@nc16_w2_sparse_m1024_n768_32core :580) | checked-in | ring small-B path (ring:1522) | details | 117,916 |
| 7 | `nc16_npu_gemm_bfp16.loom` (3 kernels: m64_n512_k768 :1518, m64_n1024_k768 :2980, m64_n512_k512 :4442) | `gen_npu_prefill_bridge.py:494,1365` | checked-in (python engine) | details | 380,568 |
| 8 | `nc16_npu_moe_2pass.loom` (@nc16_moe_w1_act_pack_2pass_32core :1487) | `gen_npu_prefill_bridge.py:1186` | checked-in (python engine stage 1) | details | 591,964 |
| 9 | `nc16_4k_dense_m49152_n1024_k3072.loom` (regenerated) | `gen_4k_dense_sparse.py:861` | **production ring phase a1** (ring:1483-1496) | details | 392,604 |
| 10 | `nc16_4k_w2_m61440_n768_k4096.loom` (regenerated, vshare) | `gen_4k_dense_sparse.py:865` | ring variant | details | 569,548 |
| 11 | `nc16_4k_w2_2pass_m61440_n768_k4096_p256.loom` (regenerated) | `gen_4k_w2_2pass_fast.py:750-755` | **production ring phase c, B>=512 4-bind xl tier** (ring:1506-1521) | summary (details cap-killed 626,012) | 186,796 |
| 12 | `nc16_4k_gdp_512.loom` (regenerated) | `gen_gdp_fast32.py:1194-1202` | **production ring phase d** (ring:1554) | details | 456,928 |
| 13 | `nc16_4k_dsa_512.loom` (regenerated) | `gen_dsa_fast.py:1131-1139` | **production ring phase e** (ring:1556) | details | 443,432 |

the ring at f59f5a1 has two kernel paths: path 1 (~ring:990-1010) loads the checked-in `nc16_npu_*` kernels; path 2 "4k fuse" (~ring:1476-1564) loads the generated `nc16_4k_*` kernels. the 11,062 ms baseline ledger (`results/arch_v7/01_npu_4k_prefill.md` section 3) matches path 2 byte-for-byte (sections 4 and 5 below prove this from compiler output).

generation runs (cpu-only, nice 19): `gen_4k_dense_sparse.py` -> 8 kernels rc=0; `gen_4k_w2_2pass_fast.py` -> 8 kernels rc=0; `gen_gdp_fast32.py` -> 2 rc=0; `gen_dsa_fast.py` -> 2 rc=0. all outputs in `/tmp/dissect_v6/13/gen4k/`.

## 2. prior claims verified first-hand this hunt

| claim (source) | this hunt's first-hand result | verdict |
|---|---|---|
| corpus emits `mma.bfp16ebs8.sparse.ey` x2,048 (hunt 08:123, #1046) | `git grep`-style census over all 18 `kernels/npu/*.loom` at f59f5a1: **2,048** exactly (1,536 sparse_w2 + 128 moe_prefill + 128 w2_sparse_m1024 + 128 w2_sparse_m256 + 128 w2_2pass_compact); dense `m8n8k8` corpus = 3,479 | **verified** |
| dense microkernel 591 -> 587 pkts, 1.1465 cyc/MMA (1800 report section 2) | `placed_functions.packets_per_call` in k4k_dense_m49152 details: `v3_uk_mmul_spec*` = **587**, `v3_uk_acc_spec*` = **587** (all 32 specs) | **verified** (packets); cyc/MMA derived below |
| sparse vshare acc 525 -> 521 pkts, mmul 508 -> 503 (1800 report) | k4k_w2_m61440 details: `v3_uk_acc_spec*` = **521**, `v3_uk_mmul_spec*` = **503** | **verified** |
| fused 2-pass `@v3_uk_mmul_p2` 829 -> 715 pkts (-13.8%), 1.2413 cyc/MMA (1800 report) | k4k_w2_2pass_m61440 summary `placed_functions`: `v3_uk_mmul_p2_spec*` = **715** (all 32 specs) | **verified** (packets); mma count discrepancy noted in section 5.4 |
| phase a1 = 749 x 274.07 MB (arch doc ledger) | k4k_dense_m49152 `pipeline_external_copies`: read 173,408,256 B + write 100,663,296 B = **274,071,552 B = 274.07 MB/call** | **verified to the byte** |
| phase c = 235 x 292.4 MB, a_k_equiv=4608 (arch doc ledger) | k4k_w2_2pass_m61440 summary: read 197,984,256 B + write 94,371,840 B = **292,356,096 B = 292.36 MB/call**; read minus 3,342,336 B weights = 194,641,920 B = 61440 x 4608 x 11/16 **exactly** | **verified to the byte** |
| no cycle/latency keys in details reports (hunt 06 section 4.2) | streaming key scan over all 8 details reports obtained this hunt (k4k_dense_m49152 110 MB, k4k_w2_m61440 180 MB, gdp_prefill 173 MB, dsa_prefill 161 MB, moe_2pass 192 MB, dense_bfp16 116 MB, gemm_bfp16 85 MB, w2_sparse_m1024 37 MB): **0** matches for `cycle\|latency\|stall\|bank_conflict` in every file (scratch `out/cyclekey_check.txt`) | **verified** (8 files first-hand) |
| hazard_gap_count = 0, spills = 0 everywhere (hunt 05) | **0 / 0 in all 13 compiles** (module and per-entry sums) | **verified** |
| bank conflict counters exist | **no such keys anywhere** in any report or dumped source (this hunt + hunts 05/06 greps) | **counters do not exist; bank conflicts as a measured quantity remain UNVERIFIED** |

## 3. compile-report census (all 13 kernels)

columns: instr/coiss = emission instruction count and coissued count; s1 = single-node band groups (serial chains, details mode only); lock = synchronization.lock.acquire band groups; deps = schedule dependency count; peak = peak live registers; bank = max bank storage used / 65,536 B capacity; tmem/head = max tile local memory / min headroom; rsv = reserved storage bytes (array SRAM total = 32 x 64,000 + 8 x 524,288 = 6,242,304 B); dma = external copy bytes per phase call (read + write).

| kernel | instr | coiss | s1 | lock | deps | peak | bank | tmem/head | rsv | dma B/call |
|---|---|---|---|---|---|---|---|---|---|---|
| k4k_dense_m49152 (prod a1) | 45,824 | 26,352 (57.5%) | 2,176 | 480 | 811,648 | 20 | 65,536 FULL | 512,000 / 2,032 | 5,980,672 (95.8%) | 274,071,552 |
| k4k_w2_m61440 (vshare) | 40,992 | 27,696 (67.6%) | 2,400 | 480 | 981,312 | 19 | 65,536 FULL | 488,448 / 5,104 | 5,706,240 (91.4%) | 270,729,216 |
| k4k_w2_2pass_m61440 (prod c) | 50,368 | 34,656 (68.8%) | n/a (summary) | n/a | n/a | n/a | 65,536 FULL | 488,448 / 5,052 | 5,707,904 (91.4%) | 292,356,096 |
| k4k_gdp_512 (prod d) | 91,224 | 14,496 (15.9%) | 17,952 | 368 | 171,536 | 24 | 16,896 | 63,168 / 2,368 | 2,020,352 | 21,780,480 |
| k4k_dsa_512 (prod e) | 71,309 | 15,659 (22.0%) | 11,210 | 528 | 338,370 | 23 | 65,536 FULL | 93,440 / 27,712 | 1,729,792 | 12,832,768 |
| gdp_prefill (checked-in) | 90,968 | 14,128 (15.5%) | 27,048 | 256 | 157,752 | 24 | 16,896 | 62,912 / 2,624 | 1,717,248 | 21,780,480 |
| dsa_prefill (checked-in) | 82,208 | 18,848 (22.9%) | 14,233 | 448 | 383,605 | 25 | 65,536 FULL | 93,440 / 27,776 | 1,931,264 | 18,583,552 |
| moe_2pass (stage-1 pack) | 97,824 | 20,608 (21.1%) | 16,288 | 128 | 596,640 | 25 | 65,536 FULL | 86,528 / 22,528 | 2,019,328 | 4,009,984 |
| moe_prefill (stage-2, summary) | 124,768 | 45,728 (36.7%) | n/a | n/a | 2,417,824 | 32 | 64,000/65,536 | 64,000 / 28,288 | 1,658,880 | 7,729,152 |
| sparse_w2 (legacy, summary) | 56,160 | 52,544 (93.6%) | n/a | n/a | 2,235,712 | 17 | 25,600 | 25,600 / 40,704 | 999,424 | 204,800 |
| dense_bfp16 (legacy) | 52,736 | 49,056 (93.0%) | 544 | 64 | 1,480,640 | 18 | 22,528 | 25,600 / 39,936 | 999,424 | 180,224 |
| gemm_bfp16 (3 kernels) | 41,600 | 32,384 (77.8%) | 1,728 | 384 | 1,065,632 | 24 | 44,032 | 44,032 / 43,008 | 1,073,152 | 2,441,216 |
| w2_sparse_m1024 | 10,177 | 4,832 (47.5%) | 1,633 | 224 | 191,329 | 17 | 65,536 FULL | 160,768 / 9,728 | 3,072,000 (49.2%) | 22,282,240 |

instruction mix highlights (module static mix): k4k_dense matrix 32,768 / vec 34,304 / descriptor 76,560; k4k_w2_2pass matrix 30,720 / vec 33,024 / descriptor 96,464; gdp_prefill matrix 2,040 (**2.2%** of instr) / scalar 34,008 / descriptor 59,672; k4k_gdp_512 matrix 3,896 (4.3%) / scalar 25,888; dsa_prefill matrix 8,064 (9.8%) / vec 28,574 / scalar 20,539 / descriptor 72,679; k4k_dsa_512 matrix 7,360 (10.3%); moe_2pass matrix 12,736 / scalar 36,480 / descriptor 87,648; moe_prefill matrix 37,312 / scalar 35,808 / **descriptor 156,800** / regmove 22,144; sparse_w2 matrix 49,152 (= 1,536 x 32) / vec 49,152.

band-group origins (details mode): gdp_prefill register-move 8,424 + scalar-alu 8,144 + control 5,056 + local-memory 3,056 (matrix only 720); k4k_gdp_512 register-move 6,160 + scalar-alu 4,264 + control 3,368; dsa_prefill register-move 5,098 + scalar-alu 3,677 + control 2,432 + local-memory 2,820; k4k_dsa_512 register-move 3,915 + control 2,176 + scalar-alu 3,213; moe_2pass scalar-alu 8,800 + register-move 2,880 + control 2,816; dense kernels: matrix-dominated (dense_bfp16 matrix 49,152 + vec 49,152 volume, only 544 s1).

## 4. mission item 1: dense gemm at 43.00 TF vs 58.98 TF peak

### 4.1 kernel identity

production phase a1 at f59f5a1 = `nc16_4k_dense_m49152_n1024_k3072` (xl tier; ring:1483-1496 loads m49152/m32768/m16384/m4096 tiers), generated by `gen_4k_dense_sparse.py:858-861` (`generate_4k_dense_vshare`, m_blk=2, k_blk=512; header :5-16 documents vertical-neighbor weight sharing, a_cap=2/b_cap=2/mt_a_cap=2 full double-buffering inside 62.5 KiB core SRAM, zero-ERT 16-S2MM flat C egress). the checked-in legacy pair (`nc16_npu_dense_bfp16.loom` from `gen_npu_kernels.py:584`, `nc16_npu_gemm_bfp16.loom` from `gen_npu_prefill_bridge.py:494`) are M=64 micro-kernels (180 KB and 2.44 MB DMA per call) used by the python engine path, not the ring ledger.

### 4.2 cyc/MMA, first-hand

microkernel census from the regenerated production source (`/tmp/dissect_v6/13/gen4k/nc16_4k_dense_m49152_n1024_k3072.loom`):

- `@v3_uk_mmul` (noinline, .loom:31-1190): **504** `mma.bfp16ebs8.m8n8k8`, **587** packets/call -> 1.1647 cyc/MMA
- `@v3_uk_acc` (noinline, .loom:1192-2391): **512** mma, **587** packets/call -> **1.1465 cyc/MMA** (matches the 1800 report exactly)
- operand pops inside acc: 256 `vlda.pop.bfp16ebs8` (224 + 32 buffered64) + 256 `vldb.pop.bfp16ebs8` = **2.0 MMAs per A pop and 2.0 per B pop** (2x2 register blocking)
- ISA model (generator header `gen_npu_kernels.py:24-27`): m8n8k8 = M8 K8 N8 = 512 MACs/cycle = 1,024 FLOPs/cycle, control words 780/781; peak 58.98 TF = 32 tiles x 1.80 GHz x 1,024 FLOP assumes 1.000 cyc/MMA issue

combined per dispatch (K=3072, k_blk=512 -> n_k=6; ki=0 uses the zero-acc mmul variant, ki>0 the acc variant): 6 x 587 = 3,522 packets per (504 + 5 x 512 = 3,064) MMAs = **1.1496 cyc/MMA** -> static VLIW ceiling = 32 x 1.80e9 x 1,024 / 1.1496 = **51.3 TF**.

### 4.3 where the 27% goes (decomposition)

| level | TF | cyc/MMA | cause |
|---|---|---|---|
| hardware peak | 58.98 | 1.000 | issue-model assumption (gen_npu_kernels.py:24-27) |
| static VLIW ceiling (measured packets) | 51.3 | 1.1496 | 587-packet microkernels: bf16 C store/reload round-trips at k_blk=512 boundaries (forced by bit-exact rounding, arch doc section 2) + A/B pop/fill + prologue/epilogue; only 4 `mbms x4` accumulators exist (1800 report section 2) |
| after dynamic stalls | ~45 | ~1.31 | ~12% dynamic SRAM-bank/DMA-arbitration stalls, **prior-hunt live measurement** (1800 report: 45.20 TF pure-SRAM vs 51.10 TF static @ 1.80 GHz), not compiler-visible, not re-verified this hunt (cpu-only) |
| measured | 42.18-43.00 | ~1.37 | prior telemetry: `npu_sparse_clean_xl_live.json` b=32768 warm dense_gemm_ms 5,491.61 @ 42.177 TF; arch doc ledger 43.00 TF = 72.9% of peak; residual ~5-7% = dispatch ramp + ingress/egress overlap loss |

### 4.4 DMA-to-core vs compute balance (the gap is NOT DMA)

- per call: 274.07 MB DMA (verified, section 2) vs 309.18 GFLOP (49152 x 1024 x 3072 x 2) = **0.886 B/FLOP**
- measured phase rate 38.11 GB/s (arch doc ledger) = 43.00 TF x 0.886 B/FLOP **exactly** -> the kernel is compute-bound and DMA keeps up precisely; DMA sits at 53% of the 71.38 GB/s machine record (hc_aux), DRAM floor 2,876 ms vs measured 5,386.8 ms
- conclusion: MemTile/Shim DMA is not starving dense compute; the binder is the issue rate inside the 587-packet microkernel plus dynamic stalls

### 4.5 SRAM and double-buffering state (xl tier, details report)

- max tile local memory 512,000 B (memtile) with **2,032 B minimum headroom**; bank storage **65,536/65,536 FULL**; reserved storage **5,980,672 B = 95.8% of the entire 6,242,304 B array SRAM**; max worker code 9,554 B
- double-buffering is already fully on (a=2, b=2, mt_a_cap=2 per generator header); the sparse-clean live shootout (prior hunt, marked) measured c double-buffering (`c_core_cap=2`) as **-19..-20% sparse / -3% dense, rejected**, root cause: per-mo pair sync and per-ki vertical-neighbor a-sync handshakes (2 channel round-trips per ki per core) dominate; the c-copy itself is only ~144 cycles per mo (~0.4%)
- why not 52-56 TF: that needs cyc/MMA <= ~1.10, i.e. removing the C round-trip or the pop/fill overhead. the C round-trip is forced by bit-exact bf16 rounding at k_blk boundaries (arch doc section 2: c is rounded to bf16 and stored/reloaded between microkernel calls) and by the 4-accumulator register file; changing k_blk or the mma shape moves rounding boundaries = class-b, forbidden under the strict lossless constraint. arch doc lever l6d's honest ceiling: **43 -> 47-50 TF** (-300..-725 ms), via m/n placement, double-buffering and sync overhead only, inside identical rounding boundaries. the header's 76-78% utilization claims (`gen_4k_dense_sparse.py:5-15`) are at k_blk=256 = class b (arch doc section 3.2 note).

## 5. mission item 2: 2:4 sparse moe w2 (`mma.bfp16ebs8.sparse.ey_qex`)

### 5.1 ISA facts (generator header `gen_npu_kernels.py:14-27`, prior-hunt "hardware-verified on live silicon" claim, not re-verified cpu-only)

- instruction `mma.bfp16ebs8.sparse.ey_qex` (VMAC_f_vmac_bfp_vmul_bfp_core_EY_QEX), control words 940 (accumulate) / 941 (zero_acc)
- shape M=8, K=16, N=8 -> **1,024 MACs/cycle = 2,048 FLOPs/cycle (2.0x dense)**; sparse peak 117.96 TF = 2 x 58.98
- LHS (EY): dense 8x16 bfp16ebs16, 136 B via 2x `vlda.pop.bfp16ebs16`; RHS (QEX): 2:4 sparse 8x16, 88 B via 1x `vldb.pop.bfp16ebs8.sparse` (u16 mask + u8 shared exponent + i8[8] mantissas per column); accumulator 64x FP32 (8x8)
- corpus census at f59f5a1: **2,048 static sparse.ey_qex occurrences** (section 2)

### 5.2 production kernel identity and microkernel packets

production phase c at f59f5a1 (B>=512 4-bind path, ring:1506-1521) = `nc16_4k_w2_2pass_m61440_n768_k4096_p256` at the xl tier, generated by `gen_4k_w2_2pass_fast.py:742-756`. its header (:1-27) claims: single-kernel fused exact 2-pass (pass-1 k_p1=4096 + pass-2 k_p2=256 hot overflow columns accumulated into the **same** core SRAM C tile, reusing the same EY weights resident in MemTile -> 0 extra W DRAM reads, 0 extra C DRAM reads/writes), replacing both the 13.0 TF legacy pass-2 (`gen_w2_2pass_compact.py`) and the synthetic 1.025x bench multiplier; claimed ~60-61 TF effective at k_p1=4096+k_p2=256 and ~69+ TF at k_p1=3584 (ReLU^2 cold-K zero-skip). **these TF figures are generator-header/prior-hunt claims, not re-verified this hunt.**

microkernel census (regenerated source + compile report):

- `@v3_uk_mmul_p2` (fused, `gen_4k_w2_2pass_fast.py:152-300`, "one accumulator lifetime, 4 live ep pointers, 0 ep spills, 0 C BF16 store/reload between pass-1 and pass-2"): **715 packets/call verified** (all 32 specs, summary `placed_functions`); raw mma grep in the generated source = **564** vs the doc's 576 (12-MMA discrepancy, unresolved, likely a peeled zero-acc first step or a function-boundary artifact; cyc/MMA = 715/576 = 1.2413 per doc, or 715/564 = 1.268 by raw count)
- `@v3_uk_acc` (same file, .loom:2039-3456): 384 mma; in the vshare variant (k4k_w2_m61440, details): 521 pkts / 384 MMAs = **1.3568 cyc/MMA**, mmul 503/372 = 1.3523; pops inside acc: 384 `vlda.pop.bfp16ebs16` (EY) + 192 `vldb.pop.bfp16ebs8.sparse` (QEX) per 384 MMAs
- vshare combined per dispatch (K=4096, n_k=8): 503 + 7 x 521 = 4,150 packets per (372 + 7 x 384 = 3,060) MMAs = **1.356 cyc/MMA** -> static ceiling = 32 x 1.80e9 x 2,048 / 1.356 = **87.0 TF**

### 5.3 measured vs ceilings, and the 90-110 TF verdict

- measured (prior telemetry, marked): sparse_w2_ms 1,433.04 @ **65.01 TF** (xl live json, b=32768 warm), 1,446.37 @ 64.41 TF (4k_fuse live json); arch doc ledger 64.70 TF = 54.9% of 117.96 TF peak
- vs static ceiling: 65.0 / 87.0 = **74.7%** (vshare path); the fused 2pass path's static ceiling is higher (1.2413 cyc/MMA on the fused call -> ~95 TF for that call shape)
- vs bandwidth: 292.36 MB/call per 386.5 GFLOP/call (61440 x 768 x 4096 x 2) = **0.756 B/FLOP** (4-bind) or 0.70 (vshare k4096). 90 TF needs 63-68 GB/s combined, 110 TF needs 77-83 GB/s, vs the **~58 GB/s combined LPDDR5X roof observed live on this NPU** (sparse-clean report section 4.2, prior hunt). realistic bandwidth cap ~**76-82 TF**; measured 64.4-65.0 TF = 79-85% of that cap
- **verdict: 90-110 TF is bandwidth-forbidden at the current bytes/FLOP.** reaching it requires cutting bytes/FLOP (A-reuse across n-slices, weight residency) or accepting class-b changes; the fused 2pass kernel raises the compute-side ceiling but not the DRAM roof. the mission's "is MemTile DMA starving the sparse mma" answer: **no**: phase c runs at 48.92 GB/s (arch doc) = 69% of the 71.38 record while compute-bound at 0.756 B/FLOP; DMA keeps up, issue rate + dynamic stalls + the DRAM roof are the binders

### 5.4 the 16,288 single-node serial groups: location and root cause

- location: **moe_2pass** (`@nc16_moe_w1_act_pack_2pass_32core`, moe_2pass.loom:1487), the python-engine stage-1 activation pack (`engine/npu_prefill.py:2366` elf_w1), **not** the ring phase-c kernel. details: instr 97,824, coiss 20,608 (**21.1%**), **s1 16,288**, bands 82,592/110,688 (band_max 48), lock 128, deps 596,640, peak 25, bank FULL, reserved 2,019,328 B, DMA 4.01 MB/call. (the production 2pass xl kernel's s1 is unknown (details cap-killed); the vshare variant shows s1 = 2,400, i.e. the production sparse mma path is not serial-chain-bound)
- root cause, first-hand in `gen_npu_prefill_bridge.py` (`_emit_clamped_relu2_and_qex_2pass` :905-1183):
  - scalar top-2/4 selection per 4-tuple: 3-deep dependent `scalar.cmpi`/`scf.select` chains for top-1 (:1091-1099), mask-out + second 3-deep chain for top-2 (:1101-1115), pa/pb sort + exact-complement index select trees (:1117-1140), and **4-deep serial mask OR chains threaded across the 4 groups** (:1142-1164)
  - **2 out-of-line `func.call @pack_qex11` per token** (:1177-1178); the helper is deliberately out-of-line ("sharing this helper for pass 1 & pass 2 keeps code size well below 16 KB", :969-972) and contains a 7-deep max select chain (:987-989), 8x inlined `quant_pos_u32_to_i32` each with an `scf.if` (:934-966), a 7-deep overflow OR chain (:993-997), 8x `scf.if` re-quant (:999-1006), and **11 scalar `view.store` byte stores** (:1012-1030)
  - a **256-iteration scalar element-at-a-time ReLU loop** (:1053-1058) before the vectorized clamped_relu2 (:1062-1073)
- stage-2 (`moe_prefill`, `@nc16_moe_w2_sparse_32core`, engine:2367): summary mode shows instr 124,768, coiss 45,728 (**36.7%**), descriptor 156,800, scalar 35,808, regmove 22,144, **core tile local memory FULL at 64,000 B**, bank 64,000/65,536, peak live registers **32 (highest of all 13 compiles)**, deps 2,417,824, 0 spills; DMA 7.73 MB/call; 128 static sparse.ey_qex
- legacy `sparse_w2` (`@nc16_sparse_w2_32core`, the #837 per-expert kernel, M=64): **93.6% coissue**, bank 25,600/65,536, tmem headroom 40,704 B, DMA 204.8 KB/call, well packed; its limiter is nowhere near VLIW packing
- mission either/or answer: the pack/index generation **does** stall the VLIW pipeline, but in the python-engine stage-1 path (moe_2pass, 21% coissue, 16,288 serial groups of scalar select chains), not in the production ring phase-c sparse mma (67.6-68.8% coissue, s1 2,400 in the details-compiled variant). MemTile DMA starves neither. no tiles/channels are obviously wasted in the production kernel; its SRAM is instead nearly exhausted (reserved 91.4-95.8% of array SRAM at xl tier, bank FULL).

## 6. mission item 3: gdp (27,048 serial groups) and dsa prefill

### 6.1 gdp

two variants compiled (identical DMA bytes 21,780,480 B/call = read 19,814,400 + write 1,966,080):

- checked-in `gdp_prefill` (`@nc16_gdp_fused_24core`): instr 90,968, coiss 14,128 (**15.5%**), **s1 27,048 (worst of all kernels)**, band_max 16, lock 256, deps 157,752 (lowest of the big kernels; the chains are serial *within* bands), peak 24; matrix only **2,040 = 2.2%** of instructions; tmem 62,912 B with **2,624 B min headroom (tightest of all 13)**; origins register-move 8,424 + scalar-alu 8,144 + control 5,056 + local-memory 3,056
- production `k4k_gdp_512` (`gen_gdp_fast32.py`): instr 91,224, coiss 14,496 (15.9%), s1 17,952, band_max 8, lock 368, tmem headroom **2,368 B**, max worker code 12,930 B; top packet function `c5_qk_u_and_pack_udec_low` = 297 pkts/call; matrix 3,896 = 4.3%

root causes, first-hand in `gen_gdp_prefill.py`:

- **12+ `noinline` low-IR helpers** = call barriers that block cross-call pipelining: `zero_1024b` :218, `poly7_tanh_64_low` :276, `vtanh_64_low` :313, `bcast_col_8x8` :333, `bcast_row_8x8` :352, `gather_o_4tok` :376, `extract_8x16_s256` :446, `extract_8x16_T` :480, `pack_8blks_bf16_to_bfp8` :519, `mmul_8x8_bf16` :569, `mma_2x2_k32` :611, `s_decay_mma_2x2_k24` :666, `vsilu_64_bf16` :737/:752
- `@vsum64_via_buf` **noinline** (:824-857): store-to-scratch + 4x16 reload + tree add + **4-level serial shuffle-reduction chain** (2 `shfl_f32x16` + 1 add per level, latency-bound) + scalar load; called at :1003 (L2 norm denominator) and :1740 (GroupRMSNorm variance), per the gdp crush report (prior live hunt, marked): 32x L2 norm + 8x GroupRMSNorm per chunk, each a latency-bound chain that cannot pipeline across iterations due to the noinline barrier
- **cap1 single-buffered core input channels** (:1895 `c5_ich`, :1904-1905 `ich`/`och`) vs cap2 memtile channels (:1882-1889); double-buffering the 6,400 B input packet needs +6,400 B against 2,368-2,624 B headroom (the gdp crush report measured a 2,688 B overflow on the fast24 variant)
- **immediate `kernel.async.wait %g {newer_groups = 0}` after every async copy** (:1792, :1836, :1854) = fully serialized shim DMA
- geometry (:29-46): GDP_HEADS=24, HEADS_PER_COL=3, IN_PKT_BYTES=6,400 (4 tokens), OUT_PKT_BYTES=2,048, S state 16,384 B/head; the "24core" symbol name is stale per arch doc l12 (kernel places on all 32 tiles: program_count=32 in both compiles)
- prior-live context (marked, not re-verified): gdp 92.0 us/tok, 28.72 GB/s vs the 71.38 record, ~5% mac utilization (141.9 MFLOP/tok budget), 67.7 us/tok non-DRAM overhead spread across reductions, format conversions, MMA SRAM round-trips, WY1->WY2 strict serialization, single input buffer, serialized DMA waits; falsified levers: WY1 gen-time unroll (+3.5% slower live), inv19 table decode (compile fail XDNA/058, +1,806 B over the 16,384 B program SRAM limit)

### 6.2 dsa prefill

- checked-in `dsa_prefill` (2 kernels, 64 entries): instr 82,208, coiss 18,848 (**22.9%**), s1 14,233, band_max 14, **lock_tags 448**, deps 383,605, peak 25; bank **FULL** 65,536/65,536; tmem 93,440 B / 27,776 B headroom; reserved 1,931,264 B; matrix 8,064 = 9.8%; **576 external copies (most of any kernel)**: read 13,864,960 + write 4,718,592 = **18.58 MB/call**
- production `k4k_dsa_512` (`gen_dsa_fast.py`): instr 71,309, coiss 15,659 (22.0%), s1 11,210, **lock_tags 528 (highest of all 13 compiles)**, deps 338,370, peak 23; bank FULL; max worker code only 2,530 B; matrix 7,360 = 10.3%; top packet function `pack_8blks_bf16_to_bfp8` = 192 pkts/call; DMA read 8,114,176 + write 4,718,592 = **12.83 MB/call**
- root causes, first-hand in `gen_dsa_prefill.py`: noinline `@dsa_qk_softmax_tok` (:600), noinline `s_decay_mma_2x2_k32` (:264), `bcast_row_8x8` (:319), `pack_8blks_f32_to_bfp8` (:342); the same **immediate `kernel.async.wait {newer_groups = 0}` anti-pattern** at :784, :801, :918 (attn) and :1098, :1115, :1230 (indexer)
- measured context (prior telemetry, marked): dsa_ms is remarkably stable at **563.2-567.2 ms** across all five f59f5a1-era live jsons (8 layers; arch doc: 256 dispatches, bytes "unmeasured"). first-hand compiler bytes: 12.83-18.58 MB/call for the seq-512 variants; **if** the 256 dispatches map 1:1 to phase calls that implies 3.3-4.8 GB total -> **5.8-8.4 GB/s effective**, issue/serialization-bound, not bandwidth-bound. the dispatch-to-call mapping is **unverified** (the ring may load the seq-2048 variant, ring:1003/:1556)
- contested doc fact: `gen_dsa_prefill.py:4` header mentions "topk=2048" in the model description while the arch doc l9 audit states the generator emits no top-k at all, unresolved and unverified

## 7. ranked npu strike list (exact edits)

1. **dense 43 -> 47-50 TF (arch doc l6d, -300..-725 ms, class a-cond)**: retile m/n placement + sync overhead inside identical rounding boundaries in `gen_4k_dense_sparse.py` (microkernels emitted via `gen_zero_cpu_w1_w2_fast.py`, landed at generated .loom:31/:1192). measured constraints this hunt: at the m49152 xl tier memtile is at 512,000 B with 2,032 B headroom, bank FULL, reserved 95.8% of array SRAM, retiling room is nearly zero there; try the m32768 tier (ring:1487) where reserved storage is lower. do not touch k_blk or the mma shape (class-b, moves rounding boundaries). expected ceiling 47-50 TF, not 52-56.
2. **sparse: stop chasing 90-110 TF** (bandwidth-forbidden: needs 63-83 GB/s vs the ~58 GB/s observed roof). highest-value sparse lever instead: **live-verify the fused 2pass kernel already wired in the ring** (`gen_4k_w2_2pass_fast.py`, ring:1506-1521); its header claims ~60-61 TF effective with real hardware pass-2, replacing the synthetic 1.025x multiplier and the 13 TF legacy pass-2, and claims to unlock converting 4L MLP w2 + 28L shared w2 from dense (~41 TF) to sparse. those claims are unverified; a live A/B at b=32768 is the next step. second: cut bytes/FLOP below 0.756 (A-reuse across n-slices, weight residency) to raise the ~76-82 TF bandwidth cap.
3. **moe python-engine path (only if that path is on the v6.nc16 critical path)**: vectorize the scalar top-2/4 selection in `gen_npu_prefill_bridge.py:1077-1180` (3-deep dependent select chains -> vector compare + mask), inline `@pack_qex11` (:969-1031) spending program SRAM (moe_2pass max worker code 13,364 B vs 16,384 B limit, headroom exists), and vectorize the 256-iteration scalar ReLU loop (:1053-1058). the ring phase c does not use this path, so rank it below 1-2 unless the engine path matters.
4. **gdp (27,048/17,952 serial groups, 15.5-15.9% coissue)**: (a) inline `@vsum64_via_buf` (`gen_gdp_prefill.py:824-857`) at its call sites :1003 and :1740 so the scheduler can pipeline the reduction chains; (b) replace the per-packet `kernel.async.wait {newer_groups = 0}` (:1792/:1836/:1854) with a small ring of outstanding groups; (c) free the ~2,688 B needed for input double-buffering by aliasing scratch regions (gdp crush report "what would actually be needed" items 1/3/5). binding constraint: program SRAM (max worker code 12,930-15,938 B vs 16,384 B); bank 3-6 KB first by converting unrolled low-IR helpers to hardware loops (crush report item 4).
5. **dsa (448-528 lock groups, 22% coissue, highest lock count)**: same anti-pattern family: per-packet async waits (`gen_dsa_prefill.py:784/:801/:918/:1098/:1115/:1230`) and noinline `@dsa_qk_softmax_tok` (:600). first establish the real per-dispatch byte count live (compiler says 12.83-18.58 MB/call for seq-512 variants; effective rate ~6-8 GB/s if the 256-dispatch mapping holds), at that rate dsa is issue/serialization-bound, so the async-wait ring and softmax inlining are the levers, not DMA geometry.

## 8. skipped, lossy, unverified (do not read past this)

- **details-mode reports do not exist for sparse_w2, moe_prefill, k4k_w2_2pass_m61440** (the three biggest sparse kernels): peaks 616,580 / 625,760 / 626,012 KiB exceeded the 0.6 GiB cap and were sampler-killed; only summary mode was obtained -> **no band/s1/lock data for those three** (s1 for the production 2pass kernel is unknown; the vshare variant's s1=2,400 is used as proxy). this is the main lossy gap of the hunt.
- **no cycle, latency, stall, or bank-conflict counters exist anywhere in the compile reports** (0 matching keys verified first-hand on 4 large details reports; hunts 05/06 same). cycle-exact ms is not recoverable from the compiler; all cyc/MMA figures here are derived from verified packet counts / counted MMAs under the 1-packet-per-cycle issue model. bank conflicts as a measured quantity: UNVERIFIED, counters do not exist. the ~12-13% dynamic stall figure is a prior-hunt live measurement, not compiler-visible.
- **all live TF/ms/GB/s numbers are prior-hunt telemetry** (f59f5a1-era jsons and the arch doc ledger), not re-measured this hunt (cpu-only mission, no device opened).
- v3_uk_mmul_p2 MMA count discrepancy: raw grep 564 vs doc 576 (12 MMAs); packets 715 verified exactly; cyc/MMA quoted as a range 1.24-1.27.
- the dsa dispatch-to-phase-call byte mapping (256 x per-call bytes) is unverified against the ring's actual variant load.
- the generator-header ISA claims ("hardware-verified on live silicon", sparse = 2.0x dense MACs/cycle) and the 2pass TF claims (~60-61 / ~69+ TF effective) are prior-hunt/live claims, not re-verified cpu-only.
- board start/ship not performed: the summoning included no board item id and id "13" returns "no task 13".
- hunt 05's out2 reports were reused as cross-check material only after byte-identity (`cmp`) was verified against this hunt's fresh compiles.

## 9. verification list (all executed this hunt)

| check | result |
|---|---|
| 13 sequential compiles, cpu-only env, nice 19, OMP=1, rss-capped | rc=0 in final mode for all; 3 details attempts cap-killed by design (616,580 / 625,760 / 626,012 KiB) |
| byte-identity vs hunt 05 out2 reports (cmp, 4 kernels + xdna) | identical (deterministic compiler) |
| corpus census sparse.ey / m8n8k8 at f59f5a1 | 2,048 / 3,479 (matches hunt 08 #1046 number) |
| packet counts from placed_functions | dense 587/587, sparse vshare 521/503, fused 2pass 715, all matching prior doc claims |
| DMA bytes vs arch ledger | 274,071,552 B (a1) and 292,356,096 B (c) per call, matching to the byte; a_k_equiv=4608 confirmed arithmetically |
| spills / hazard gaps, all 13 compiles | 0 / 0 everywhere |
| cycle/latency/stall/bank_conflict key scan | 0 keys in all 8 details reports scanned first-hand (scratch `out/cyclekey_check.txt`) |
| stray processes at end | verified 0 after all background work ended (see final report message) |

not exercised: live npu runs of any kind (cpu-only mission); details-mode band data for sparse_w2, moe_prefill, k4k_w2_2pass_m61440 (rss cap); seq-2048 variants of gdp/dsa (only seq-512 compiled); the m4096/m16384/m32768 dense tiers and m3840/m15360/m30720 sparse tiers (only xl m49152/m61440 compiled); k3584 2pass variant; cascade dense path (ring:1476); live verification of any TF claim; bank-conflict measurement (no counters exist); the python-engine moe path end-to-end timing.
