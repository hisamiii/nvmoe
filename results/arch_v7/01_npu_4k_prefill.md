# arch track 01: pure-npu prefill >= 4,000 tok/s warm / >= 3,200 tok/s cold on xdna2, strictly lossless blueprint

worker: `nemochonk-arch01-npu4k` (seimei track arch research 01)
target host: flowz13 (rog flow z13, gentoo/openrc, ryzen ai max+ 395, xdna2 aide2p 8 col x 32 tile @ 1.80 ghz, 30.52 gib lpddr5x-8000, wd pc sn5000s)
model: nemoChonk-nano-95b-a7b, `v6.nc16`, 72 sublayers (32 gdp + 4 mlp + 8 dsa + 28 moe 512e top-10), 3-stream wide residual (hc state)
baseline: 2,962 tok/s warm / 2,223 tok/s cold at b=32768 (`ab_warm_32k` telemetry, 11,062 ms wall); #1011 ceiling 3,104-3,173 warm
hard constraint (user update): 100% strictly lossless / bit-exact. zero lossy weight quantization, zero lossy fp8/int8 conversion, zero lossy 2:4 dense pruning, zero lossy hc-state precision cuts. only lossless dataflow, sram residency, fusion, chunking, dma/compute overlap, cascade routing.
method: cpu-only read-only research. `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`, `nice -n 19`, `OMP_NUM_THREADS=1`, no device node opened, no builds, no tracked file edited, no commit/checkout.

---

## 0. headline and honest bottom line

| stack | wall ms @ b=32768 | warm tok/s | delta vs 2,962 | cold tok/s (modeled) | verdict vs targets |
|---|---:|---:|---:|---:|---|
| baseline (telemetry) | 11,062.1 | 2,962 | - | 2,223 (measured) | - |
| strict class-a only (pure dma levers, proven bit-exact by construction) | 10,713-10,820 | 3,028-3,058 | +2.2..+3.2% | ~2,890 | warm 4,000: no. cold 3,200: no |
| strict class-a + corrected router l1 | 10,548-10,720 | 3,057-3,107 | +3.2..+4.9% | ~2,950-3,050 | no / no |
| + all class-a-cond levers, conservative | 9,290.1 | 3,527 | +19.1% | ~3,305 | warm: no. cold 3,200: yes |
| + all class-a-cond levers, aggressive | 7,901.1 | 4,147 | +40.0% | ~3,844 | warm 4,000: yes, at the edge. cold: yes |
| absolute physics floor (all dma @ 71.38 gb/s record, all gemm compute @ peak, perfect overlap) | >= 6,203 | <= 5,282 | - | - | ceiling, not a plan |

honest statement: **4,000 tok/s warm is not reachable with only the levers that are proven bit-exact today.** the proven set delivers ~3,030-3,110 warm. 4,000 warm requires the conditional levers (section 6, class a-cond: the unwired w2+hcwr fusion kernel, mix-plane elimination, dense scheduling within identical rounding boundaries, gdp dma redesign, corrected router) to all pass their bitwise gates and land at the aggressive end simultaneously. the physics does not forbid 4,000 (absolute floor 6,203 ms = 5,282 tok/s, and that floor excludes dsa bytes and all non-gemm compute, so the true floor is higher), but the strict-bit-exact subset of currently-designed levers does not reach it with margin. cold 3,200 tok/s is materially easier: it is reached in the conservative stack (~3,305) because the 35.72 gb nvme stream hides under the warm wall once the serialized unpack phase is overlapped or fused.

single largest new finding vs #1011: `kernels/npu/gen_4k_w2_hcwr_fuse.py` already exists at `f59f5a1` (32-core fused exact 2-pass 2:4 sparse w2 + 3-stream hc-write + hc-read-rmsnorm, header claims it eliminates all 32 remaining standalone hc aux layers) but is **not wired into the `d651acc` ring** (phase c uses `k_w2` + phase f1 runs the 32 standalone aux dispatches separately). wiring it is worth -580..-843 ms by exact byte math (section 6, l11), more than every #1011 p-item except the router.

second finding: the #1011/d651acc router fix (p1, "hoist the 512->16 reduction out of the expert loop") is **falsified** (section 9, f6): a stale 16-candidate set provably discards the true next winner. the corrected bit-exact router algorithm is specified in section 6, l1, at a smaller saving (-100..-165 ms instead of -165..-217 ms).

---

## 1. bit-exact reference definition (read this before any number below)

the phrase "bit-exact to the v6.nc16 model weights and math" needs an operational referent, and the repo's own verification data forces the choice:

- the v6.nc16 file stores expert weights as raw mxfp4 (4-bit mantissa + e8m0 scale per 32 values, 17/32 b/weight; expert slab w1+w2 = 6,291,456 weights = 3,342,336 b raw) and dense weights / matmul activations as bfp16ebs8 (8 int8 mantissas + 1 shared exponent byte per 8 elements = 9/8 b/element; dequant `mant * 2^(exp-133)`).
- `results/bfp16ebs8_prefill_verify.json` (head) verifies mxfp4 -> bfp16ebs8 weight conversion at **max abs err 0.000e+00** (exact), but the 72-sublayer bfp16ebs8 compute flow vs the exact bf16 reference has **kl mean 0.0044, logit cosine 0.9990, top-1 agree 96.1-97.3%**. the current nPU pipeline is therefore **not** bit-exact vs a pure-bf16 reference; its defined math includes the ebs8 matmul flow (norms, softmax, gdp recurrence, router, lm head, and the hc state run in fp32/bf16).
- the hc state itself flows as **bf16, 2 b/element, in both dram packets and sram views** (confirmed in `gen_4k_hcwr_pair.py`: s records are `12*3*64` bf16 = 4,608 b; sram views `<12x3x64xbf16>`). 18,432 b read + 18,432 b written per (token, layer).

referent adopted for this blueprint: **bit-exact vs the current v6.nc16 nPU pipeline's own computed values** (ebs8 matmuls on the exact stored weights, bf16/fp32 state and norms, exact 2-pass sparse w2 as wired). every lever below is classified by whether it preserves those values bit-for-bit. this matches the user's parenthetical (no new lossy steps; weights exactly as stored; hc state stays bf16; no new pruning).

sensitivity if the user instead means bit-exact vs the exact bf16 reference: the current baseline already fails that (kl 0.0044), and removing the ebs8 activation quantization would scale activation planes from 9/8 to 2 b/element (+78%; rough estimate +207 gb of traffic, +2,895 ms at record rate, act_share=60% assumed, unmeasured). under that referent every floor in this document rises and 4,000 warm becomes unreachable by a wide margin. **user decision needed** (section 12, q1).

classification used below:
- class a: pure data movement / scheduling / exact integer selection. bit-exact by construction (same values, same order, different placement or rate).
- class a-cond: bit-exact only if a stated proof or bitwise gate passes (k-order preservation, rounding-order reproduction, isa tie semantics).
- class b: algorithmic reassociation or selection change. excluded under the strict constraint unless proven bit-exact.

---

## 2. verified ground truth (primary sources)

hardware (task statement, cross-checked against repo docs): 32 aide2p tiles @ 1.80 ghz = 58.98 tf dense bf16/int8, 117.96 tf 2:4 sparse; 60.0 gb/s read-only / 80.0 gb/s combined dram; highest rate ever measured on this part by any kernel: **71.38 gb/s** (`hc_aux`). nvme wd pc sn5000s 6.39-6.86 gb/s sequential high-qd; measured under prefill load 4.53-5.22 gb/s.

on-chip sram (generator budget literals, `gen_4k_dense_sparse.py:460-470`, `gen_4k_w2_2pass_fast.py:339-347`): core tile 64,000 b, memtile 524,288 b per column. total = 32 x 64,000 + 8 x 524,288 = 6,242,304 b = 5.95 mib. this is the entire on-chip capacity available for any residency scheme.

formats (confirmed in generators): a/b/w operands bfp16ebs8 9/8 b/elem; c outputs bf16 2 b/elem; hc state s bf16 2 b/elem; expert slabs raw mxfp4 17/32 b/weight, unpacked on-npu exactly; sparse w2 activations packed q11 (11/16 b/elem per ring buffer literal, mask+payload per group of 4).

accumulation structure (critical for bit-exactness, confirmed in `gen_4k_dense_sparse.py:215-270,746-804` and `gen_4k_hcwr_pair.py` via its helper): mma instructions are `mmul/mma.bfp16ebs8.m8n8k8`; fp32 accumulator registers are used **within** one microkernel call, but **c is rounded to bf16 and stored/reloaded between microkernel calls** (k=256 per call in the hcwr helper; k_blk=512 per ki step in legacy dense). so each output element's k=3072 reduction contains several intermediate bf16 roundings at fixed k boundaries. any lever that moves those boundaries (k_blk change, k-split, different mma shape, cascade row decomposition) changes result bits.

sources read (all via `git show`, saved under `/tmp/arch_v7/01/`):
- `d651acc:results/NPU_4K_LEAK_BLUEPRINT.md` (616 lines, the #1011 exact 2,182.5 ms leak audit)
- `f59f5a1:runtime/npu_zero_cpu_ring.cc` (2,113 lines, v6 native ring + cascade + `cold_active` gate)
- `d651acc:runtime/npu_zero_cpu_ring.cc` (1,827 lines, the ring that matches the telemetry ledger: phases a1 dense, a2 fused_hcwr, b unpack, c sparse w2, d gdp, e dsa, f1 aux, f2 router, all drain-serialized)
- generators at `f59f5a1`/`d651acc`: `gen_4k_hcwr_pair.py`, `gen_aux_prefill.py`, `gen_4k_aux_fused.py`, `gen_4k_dense_sparse.py`, `gen_fast_npu_gemms.py`, `gen_4k_cascade_dense.py`, `gen_4k_w2_2pass_fast.py`, `gen_4k_w2_hcwr_fuse.py`, `gen_gdp_fast32.py`, `gen_dsa_fast.py`, `gen_4k_mxfp4_dense.py` (two read-only scan subagents extracted constants; all claims below carry file:line or are marked unconfirmed)
- `ARCHITECTURE_SPEC.md`, `STATUS.md`, `results/bfp16ebs8_prefill_verify.json`, `results/bfp16ebs8_ablation.json` at head
- `f59f5a1:scripts/bench_npu_zero_cpu_prefill.py` (cold slab counts, sparse-fetch simulation)

---

## 3. complete millisecond ledger, b=32768, every ms accounted

baseline telemetry (`d651acc` blueprint section 1) with every byte count re-derived from ring buffer literals and generator dma-loop formulas; all identities reproduce telemetry exactly (machine-checked, `/tmp/arch_v7/01/final_numbers.py`):

| phase | ring lines (d651acc) | dispatches | exact dram gb | ms | gb/s | % wall | byte derivation (reproduces telemetry) |
|---|---|---:|---:|---:|---:|---:|---|
| a1 dense gemm (non-wo) | 1552-1613 | 749 | 205.30 | 5,386.8 | 38.11 | 48.7% | 749 x (49152x3072x9/8 a + 2x1,769,472 w + 49152x1024x2 c) = 749 x 274.07 mb = 205.28 gb |
| a2 fused_hcwr (40l wo + hc) | 1618-1638 | 375 | 65.85 | 1,136.4 | 57.94 | 10.3% | 273 x 181,002,240 + 102 x 161,095,680 (lg/ld literals) |
| b mxfp4 unpack | 1640-1658 | 0 warm | - | 0.0 | - | - | cold only |
| c sparse w2 (2-pass exact) | 1660-1680 | 235 | 68.70 | 1,404.2 | 48.92 | 12.7% | 235 x (61440x4608x11/16 a + 2x1,671,168 w + 61440x768x2 c) = 235 x 292.4 mb |
| d gdp 32l | 1684-1696 | 512 | 43.76 | 1,525.2 | 28.72 | 13.8% | 512 x (78,796,800 in + 6,684,672 out) buffer-length derived |
| e dsa 8l attn+idx | 1700-1712 | 256 | unmeasured | 563.4 | n/a | 5.1% | 64 mib x3 are upper bounds only; exact bytes not derivable from ring |
| f1 hc_aux (4 mlp + 28 moe) | 1716-1732 | 512 | 57.18 | 801.0 | 71.38 | 7.2% | 16 x (4 x 100.7 mb + 28 x 113.2 mb) plane model |
| f2 router top-10 | 1736-1747 | 112 | 2.00 | 245.1 | 8.15 | 2.2% | 112 x (8192x2048 + 2048 + 8192x128) = 112 x 17.83 mb |
| **total** | | **2,111** | **442.8 + dsa** | **11,062.1** | | **100%** | sum equals measured wall exactly |

host/npu dma overhead: cpu user+sys = 132.2 ms over 2,751 total dispatches = 48 us/dispatch = 1.19% of wall, fully hidden under nPU time (`submit_pipelined` async, kMaxInflight=8); the phase sum equals the wall to 0.1 ms, so no unaccounted ms remain. all seven phases end with `drain_pipelined()`: **zero cross-phase overlap anywhere in the 11.06 s**.

dispatch-count re-derivation from ring formulas (`d651acc` ring ~1340-1400) matches telemetry: n_dense=749, n_hcwr_gdp=273, n_hcwr_dsa=102, n_seq_chunks=16 (chunk_seq=2048), n_rt_chunks=4 (rt_seq=8192); n_sparse=235 requires the `w2_is_4bind` path (multiplier 1.0, a_k_equiv=4608), consistent with the 4-bind buffer literals.

flop accounting note (honest discrepancy): ring comment claims 7.5246 gf/tok total dense; the a1 phase executes 749 x 309.18 gf = 231.6 tflop = 7.07 gf/tok, plus fused-wo 14.8 tflop (0.45 gf/tok) = 7.52 gf/tok total. consistent once a2 is included. sparse: 235 x 386.5 gf = 90.8 tflop = 2.77 gf/tok at multiplier 1.0.

---

## 4. per-phase physics floors

| phase | ms | dram floor @ 71.38 gb/s | dram floor @ 80 gb/s (spec) | compute floor | binding constraint today |
|---|---:|---:|---:|---:|---|
| a1 dense | 5,386.8 | 2,876 | 2,566 | 3,927 @ 58.98 tf (231.6 tflop) | compute, 43.00 tf = 72.9% of peak |
| a2 hcwr | 1,136.4 | 923 | 823 | 251 @ 58.98 tf (14.8 tflop) | dram rate (84% efficient) |
| c sparse w2 | 1,404.2 | 963 | 859 | 770 @ 117.96 tf (90.8 tflop) | mixed; 64.70 tf = 54.9% of sparse peak, 48.92 gb/s |
| d gdp | 1,525.2 | 614 | 548 | unestablished | **unconfirmed** (28.72 gb/s vs 71.38 record) |
| e dsa | 563.4 | unmeasured | unmeasured | unestablished | labeled compute by #1011, unmeasured |
| f1 hc_aux | 801.0 | 801 | 715 | n/a | **at the machine record; zero rate headroom, only bytes** |
| f2 router | 245.1 | 28 | 25 | selection-serial | 8.15 gb/s = 11.4% of record; 217 ms pure serialization |

absolute floor: known dram 442.8 gb @ 71.38 = 6,203 ms; gemm compute 337.3 tflop (dense-part @ 58.98 = 4,178 ms + sparse @ 117.96 = 770 ms) = 4,948 ms; perfect-overlap floor = max(6,203, 4,948) = **6,203 ms = 5,282 tok/s**, and this excludes dsa bytes and all non-gemm compute (gdp recurrence, dsa attention, router selection, rmsnorm), so the true floor is strictly higher. 4,000 tok/s (8,192 ms) sits above the floor: not physics-forbidden, but with only ~2,000 ms of realistic schedule slack above an idealized bound that no real kernel set approaches.

---

## 5. the fused_hcwr 65.85 gb wall, dissected under the lossless constraint

composition (exact, from kernel buffer literals): s_old read 24.16 gb + s_new write 24.16 gb = **48.32 gb (73.4%) is the 3-stream bf16 hc state**; a re-reads 10.85 gb (16.5%, read 3x for gdp / 6x for dsa n-slices); mix_gam+ss+pad 6.01 gb (9.1%); w 0.66 gb (1.0%).

what the strict constraint removes from the original task list:
- fp8/int8 hc-state compression: **forbidden** (lossy precision cut on state). it would have cut 48.32 gb to ~24 gb (fp8) or ~12 gb (int8); both change bits. not evaluated further.
- bf16-packed state: the state is already bf16; no cut available.
- 2:4 sparse or any pruning on the state or on dense weights: **forbidden** (and falsified for dense w anyway: frontier report measured 76.2%/61.4% of dense w groups exceed 2:4).

what remains, all class a:
1. rate: 57.94 -> 71.38 gb/s (the machine record, proven reachable by `hc_aux` on 16 tiles). confirmed root causes in `gen_4k_hcwr_pair.py`: a ingress runs on only 4 shim mm2s ports (cols 2..5, `ing_c = 2+r`); `p_bs_ing_seq` chains the 70.85 mb s stream behind the 1.77 mb w stream on the same mm2s_1 for cols 2..5 while cols 0,1,6,7 have separate b and s ingress; `mt_s_cap=8`, `mt_o_cap=4`. worth -168..-214 ms.
2. waste removal: a read once per layer instead of per n-slice (-8.13 gb, -60..-116 ms; gated on confirming the origin of the `n_b_recs <= 48` assertion, which the scan could not attribute: it is a record-count assertion, not a proven bd limit, and the derived memtile request at 48 records is 331,776 b < 524,288 b budget, so a byte-budget origin is unlikely); out-packet repack 5,760 -> 5,664 b (96 b unconsumed tail confirmed at `gen_4k_hcwr_pair.py:143-160`, -1.51 gb, -14..-19 ms); od direct egress deleting `hcw_copy_5760` (15 iterations x 6 x 64 b sram copy per chunk on the epilogue critical path, -27 ms, subsumed by the rate lever's budget).
3. residency: **falsified** (section 9, f3). on-chip sram (5.95 mib) holds the hc state of at most 339 tokens (1.03% of b=32768). keeping state on chip across layers requires chunk-major loop reordering, which multiplies moe weight traffic by the chunk count: at chunk=256 the re-reads are 12.99 tb (182 s at record rate) against 48.32 gb (0.68 s) saved; at chunk=8192 still 0.41 tb (5.7 s) vs 0.68 s. net loss at every chunk size, 8x-270x. the moe weight working set (47.9 gb raw / 101.5 gb ebs8 across 14,336 experts) is larger than the entire hc-state traffic it would save, so no chunk-major scheme can ever pay off.
4. chunk-length scaling: neutral-to-negative for this wall. hc bytes scale linearly with tokens regardless of chunk size; larger chunks only amortize dispatch ramps (already ~0 at 375 dispatches, per #1011 section 6.1 there is no dispatch-ramp penalty).

post-lever hcwr floor: 65.85 - 8.13 - 1.51 = 56.21 gb @ 71.38 gb/s = **787 ms** (aggressive) / 894 ms (conservative at ~63 gb/s). the 48.32 gb of state traffic is a hard floor for layer-major order; only a rate improvement or a math change (forbidden) moves it.

---

## 6. lever catalog with bit-exactness classification

| id | lever | class | ms saved (cons..agg) | evidence and gate |
|---|---|---|---:|---|
| l1 | router top-10: per-expert 512->16 **tree** refresh (5 levels instead of 31-deep serial chain) + 16-lane vector tournament finish implementing the identical total comparator (key desc, index asc), same `vsigmoid_64_simd_hp` key, same fp32 tree sum, same clamp 6.103515625e-5, same bf16 hi/lo weight multiply (wh*fh + wh*fl + wl*fh, no wl*fl); companion: rt_seq 8192 -> 32768 (112 -> 28 dispatches, input 67.1 mb fits b_a) | a-cond | -100..-165 | root cause confirmed (`gen_4k_aux_fused.py:133-156` 31-iteration dependent chain, `:483-511` 10x rescan with zeroing, `:497-503` tie-break lowest-index-wins). **the #1011 p1 hoist is falsified (f6)**; isa tie semantics of `vmax_lt`+`vsel` on equality unconfirmed. gate: bitwise == on top_ids and top_w vs numpy oracle at b=4096/32768 plus all-equal and strictly-decreasing tie cases |
| l2 | hcwr dma rate 57.94 -> 71.38 gb/s: 8 a-ingress ports, s on its own port (un-chain `p_bs_ing_seq`), raise `mt_s_cap`/`mt_o_cap` within the 524,288 b memtile budget | a | -168..-214 | port assignments confirmed in generator; rate record proven by hc_aux |
| l3 | hcwr read a once per layer (keep a in memtile across n-slices, re-fetch w per slice; w is 1.77 mb) | a (feasibility-gated) | -60..-116 | -8.13 gb exact; gate: confirm `n_b_recs <= 48` origin (bd/handle count vs byte budget) |
| l4 | hcwr out-packet repack 5,760 -> 5,664 b | a | -14..-19 | 96 b unconsumed tail confirmed |
| l6 | hcwr od direct egress, delete `hcw_copy_5760` | a | -27 (subsumed in l2) | 129,600 vector slots/dispatch on epilogue path; deadlock test required (srch/sdch handshake) |
| l11 | **wire the existing `gen_4k_w2_hcwr_fuse.py` kernel**: fuse phase c (sparse w2) + phase f1 (32 standalone hc aux layers) into one dispatch stream; c stays in sram, the w2-out round trip (22.2 gb write + 6.44 gb read-back) disappears | a-cond | -580..-843 | kernel exists at f59f5a1, unwired in d651acc ring; byte math: c+f1 125.9 gb -> fused 97.3 gb -> floor 1,363 ms vs measured 2,205 ms. gate: bitwise == of fused_out vs current c+f1 composition; the fused epilogue must reproduce bf16(c) rounding before the hc algebra, the 6-term mix order, trunc-before-square, the `rsqrtf<afn>` + bf16 hi/lo polynomial rmsnorm (var = ss + 0.03072, inv_rms = ir_hi*55.5 + ir_hi*(-0.07437416) + ir_lo*55.5), and the rne ebs8 pack (`vst.push.bfp16ebs8.from.fp32`, `set.rounding 12`) |
| l5 | drop mix planes from hc outputs; consumer recomputes mix = bf16(sum_s ra[s]*s_new[s]) then mix_gam in its a-ingest | a-cond | -100..-169 write, -169 more read side (agg) | rounding order fully specified by scan (bf16 trunc of mix before squaring and before norm_w multiply, then rne pack). gate: bitwise == on mix_gam all 32 layers |
| l6d | dense a1 scheduling within **identical** rounding boundaries: same ki order, same inner s order, same k_blk=512, same m8n8k8 shape, same bf16 c load/store points; only m/n placement, double-buffering, sync overhead | a-cond | -300..-725 | legacy config derived usage 63,488/64,000 b core (512 b headroom) and 512,000/524,288 b memtile: retiling room is tiny. 43.00 tf is 72.9% of peak; header claims 76-78% utilization only at k_blk=256, which moves rounding boundaries = class b. hardware bitwise equality unconfirmed without runtime comparison. honest expectation: 43 -> 47-50 tf at best under strict constraints |
| l12 | gdp dma redesign: 28.72 -> up to 71.38 gb/s (channel/port configuration, chunk geometry) | a-cond | -450..-911 | premise corrected by scan: the kernel already uses all 32 tiles (24 producers rows 2-4 + 8 consumers row 5; the "24core" symbol name is stale). limiter unconfirmed (#1011 labels gdp "mixed, not established"). bytes exact: 43.76 gb. gate: per-token op order unchanged (the visible math `M_d = (I-L)(I+L^2)(I+L^4)`, `S = dec*S + U_dec^T @ K_T` already uses a blocked polynomial form; any further reassociation is class b) |
| l13 | cold: eliminate or overlap the serialized phase-b unpack (75.6 gb ebs8 out @ 37.52 gb/s = 2,016 ms): either interleave unpack dispatches with phases that do not consume those experts, or fuse on-core mxfp4 dequant into the consumer (mx-style, proven exact 0.0 max err) | a / a-cond | cold-only, up to -2,016 exposed | phase c 4-bind already reads raw mxfp4 half-slabs (1,671,168 b); whether phase b is redundant in that config is an open question (section 12, q3) |
| l14 | cold: qd-tuned nvme streaming to the drive's 6.39-6.86 gb/s (from 4.53-5.22 measured under load) | a | cold-only: stream 7,884 ms -> 5,206-5,589 ms | pure i/o scheduling; head commit `ee6c758` already ships qd-tuned nvme specprefetch on the gpu side |
| l10 | cross-phase overlap (hide f1/hc_aux under a1's dram idle: a1 leaves ~2,511 ms of dram time idle) | a-cond | 0..-801 | blocked: needs 4-column partition generators (do not exist) or a merged kernel; two hwctx on one 8-column partition time-slice, they do not run concurrently |
| l8 | gdp parallel-scan reassociation | b, excluded | - | tree reassociation changes rounding; forbidden under strict constraint |
| l9 | dsa pruning beyond the defined math | b, excluded | - | the dsa generator emits **no top-k at all** (indexer produces all [n_q, l_kv] scores; attention is full causal within the dispatch sequence); softmax denominator makes subset attention non-bit-exact unless topk is part of the defined math. unconfirmed whether v6.nc16 defines top-2048 (spec mentions topk=2048 for kv paging on the gpu decode side) |
| l15 | cascade <-> legacy dense mode switch (the #1011 cold_active 3-line gate) | **not bit-exact across modes** | warm +77 / cold +369 if accepted | cascade distributes k over 4 row slabs (34,34,34,26) x 3 passes combined by hardware cascade (`vmov.mcd.acc`, `maddmac.bfp.ex-ex.scd`, single bf16 c store at row 2) vs legacy's per-ki bf16 c round trips: different rounding boundaries, structurally different bits (isa-level equivalence unconfirmed, near-certainly not equal). under the strict constraint one mode must be pinned as reference; the warm-legacy + cold-cascade combination is not bit-exact vs either single-mode reference |

---

## 7. target ledgers: what 8,192 ms (4,000 tok/s) requires

conservative and aggressive stacks, per phase (ms):

| phase | baseline | cons | agg | levers |
|---|---:|---:|---:|---|
| a1 dense | 5,386.8 | 5,086.8 | 4,661.8 | l6d -300..-725 |
| a2 hcwr | 1,136.4 | 894.4 | 787.4 | l2+l3+l4 -242..-349 |
| c + f1 (fused) | 2,205.2 | 1,525.2 | 1,194.2 | l11+l5 -680..-1,011 |
| d gdp | 1,525.2 | 1,075.2 | 614.2 | l12 -450..-911 |
| e dsa | 563.4 | 563.4 | 563.4 | none under strict constraint |
| f2 router | 245.1 | 145.1 | 80.1 | l1 -100..-165 |
| **total** | **11,062.1** | **9,290.1** | **7,901.1** | |
| **warm tok/s** | **2,962** | **3,527** | **4,147** | |

reading: the conservative stack (all gates pass, levers land at conservative ends) gives 3,527 warm / ~3,305 cold modeled. the aggressive stack gives 4,147 warm / ~3,844 cold modeled, crossing both targets, but it requires l6d at -725 (dense at ~50 tf within identical rounding boundaries, against 512 b of core sram headroom), l12 at -911 (gdp at the machine record rate, limiter currently unconfirmed), l11+l5 at -1,011 (fused kernel at record rate with mix planes dropped), and l1 at -165. any one of these landing at its conservative end puts warm below 4,000. **the honest prediction is 3,500-3,900 warm with the full strict program, 4,000+ only if the aggressive end holds across the board.** the remaining gap to a comfortable 4,000 would require class-b changes (k_blk/microkernel reassociation in dense, gdp scan reassociation), which the strict constraint forbids; that is a user decision, not an engineering detail (section 12, q2).

cross-check vs #1011: their p1..p5 aggressive sum was -735 ms -> 3,173 tok/s, but p1's hoist is invalid (f6) and their set did not include l11 (the fuse kernel existed unwired). replacing invalid p1 with corrected l1 and adding l11 gives a strictly-larger honest envelope than #1011 while removing a correctness bug from their plan.

---

## 8. cold prefill model (2,223 -> >= 3,200 tok/s)

cold composition at b=32768 (from `f59f5a1` bench script + ring): 10,686 cold expert slabs of 14,336 total experts (3,650 resident slots by global frequency) x 3,342,336 b raw mxfp4 = **35.72 gb** streamed via io_uring o_direct on a producer thread launched before phase a1, into a pinned ubuf ring; phase b then unpacks them on-npu (75.6 gb ebs8 out @ 37.52 gb/s = **2,016 ms, fully serialized** between a2 and c); measured nvme rate under load 4.53 gb/s (legacy dense) / 5.22 gb/s (cascade); measured cold wall 14,740 ms vs warm 11,062 ms = +3,678 ms exposed.

stream times: 35.72 gb @ 4.53 = 7,884 ms; @ 5.22 = 6,842 ms; @ 6.39 = 5,589 ms; @ 6.86 = 5,206 ms.

cold wall model: `max(warm_wall, stream_ms) + unpack_exposed + interference`, interference = legacy dense -6.02% under o_direct (~+324 ms on a1) vs cascade -0.05% (~+3 ms, but mode bit-exactness conflict, l15).

| warm stack | warm ms | stream @ 5.22 | stream @ 6.39 (l14) | modeled cold tok/s (unpack overlapped via l13, +300 ms residual, +324 ms legacy interference) |
|---|---:|---:|---:|---:|
| strict class a | 10,713 | hidden | hidden | ~2,890 |
| cons (all a-cond) | 9,290 | hidden | hidden | ~3,305 |
| agg (all a-cond) | 7,901 | hidden | hidden | ~3,844 |

findings:
1. **cold 3,200 tok/s is reached by the conservative stack** (~3,305) once l13 (unpack overlap/fusion) and l14 (qd tuning) are in; the nvme stream hides entirely under the warm wall in every stack except strict-class-a.
2. expert batching/sorting across 4k-16k tokens to cut cold bytes: **falsified at target batch sizes** (f8). per 2,048-token chunk, 20,480 routed assignments over 512 experts per layer saturate the union (coupon collector); the measured active-page keep fractions (0.55-0.66) only appear at b <= 256. at b=32768 essentially all 512 experts per layer are active, so per-chunk fetching saves ~nothing. the only byte levers are the resident-pool policy (3,650 slots) and page-level sparse w2 fetch at small b.
3. cascade scheduling math (#1005/#1011): cascade dense m16384 (nb=256) runs 2,248 dispatches vs legacy 749, +5.3 gb of w refetch = +136 ms warm (measured +106 ms), but is immune to nvme interference (-0.05% vs -6.02%), net cold +2.72%. under the strict constraint this trade is only available if cascade is pinned as the bit-exact reference mode (l15); otherwise cold keeps legacy's -6.02% interference and the model above (which charges +324 ms) applies.
4. the unpack phase is the single largest cold-specific waste (2,016 ms serialized). phase c's 4-bind path already reads raw mxfp4 half-slabs, so either phase b is redundant in that configuration (open question q3) or its output feeds a different consumer; resolving this is the first cold action.

---

## 9. falsification tests (every hypothesis that fails, with numbers)

- f1. "hcwr can lose 700 ms via rate": needs 65.85 gb in 436 ms = **150.9 gb/s = 2.11x the machine record** (71.38). falsified. (re-verified arithmetic; originates in #1011 section 0.)
- f2. "unfuse hcwr into a fast dense gemm + standalone hc kernel": +110.6 ms worse (9 dram planes per (token, layer) vs 7; c round-trips 8.05 gb). falsified as an optimization; the fusion is already correct.
- f3. "keep hc state on-chip across layers (sram residency / chunk-major)": sram holds <= 339 tokens of state (1.03% of b); chunk-major weight re-reads 12.99 tb (chunk=256) / 1.62 tb (2048) / 0.41 tb (8192) = 182 s / 22.7 s / 5.7 s at record rate vs 0.68 s of state traffic saved. **net loss 8x-270x at every chunk size. falsified.**
- f4. fp8/int8/bf16-packed hc-state compression: forbidden by constraint (lossy); bf16 is already the state format. excluded without evaluation.
- f5. 2:4 sparse on dense weights: 76.2%/61.4% of dense w groups exceed 2:4 (frontier report, real experts); also forbidden. falsified as lossless.
- f6. "#1011 router p1: hoist the 512->16 reduction out of the 10-expert loop": **falsified by counterexample**. the current algorithm re-derives the 16 lane winners after each winner is zeroed; a hoisted stale set discards the true next winner (experts 0 and 16 share lane 0 with keys 100/99, expert 1 has 98 in another lane: after removing expert 0 the correct second winner is expert 16, but a stale 16-candidate tournament can only pick expert 1). do not implement p1 as written; use corrected l1.
- f7. "cascade and legacy dense are interchangeable bit-exactly": structurally different k decomposition and bf16 rounding boundaries (4-row hardware cascade with single c store vs per-ki c round trips). not bit-exact across modes (isa-level unconfirmed, near-certain). mode must be pinned.
- f8. "expert sorting/batching cuts cold nvme bytes at 4k-16k-32k tokens": union of routed experts saturates ~512/layer per 2,048-token chunk (20,480 assignments); keep_frac measurements of 0.55-0.66 exist only at b <= 256. falsified at target sizes.
- f9. "gdp parallel-scan / further reassociation": changes rounding order; class b, excluded under strict constraint.
- f10. "dsa exact pruning gives large wins": the wired generator emits no top-k; softmax denominator makes subset attention non-bit-exact unless topk is defined math (unconfirmed). excluded/unconfirmed.
- f11. "dense reaches 50-54 tf bit-exactly": the header's 76-78% utilization figures are at k_blk=256, which moves the bf16 c rounding boundaries (class b). within identical boundaries the legacy config has 512 b core / 12,288 b memtile headroom; honest strict expectation is 43 -> 47-50 tf. the 54.5 tf figure in `STATUS.md` is for the mma instruction peak, not a bit-exact schedule.
- f12. "sparse w2 is 0.0% drop as wired": the generator computes `p2_outside_max`/`cold_max` but **never asserts them zero**; default k_p2=256 covers only the first 256 k-columns of overflow. the ring comment claims 0.0% drop; the ablation json shows the overflow pass shifts kl by -0.00015 (small, nonzero). **unconfirmed; must be verified on real routing data before calling the current path bit-exact** (if nonzero, the current baseline is already lossy vs its own ebs8 activations and the reference definition needs the user, q4).
- f13. "4,000 tok/s from proven class-a levers only": -242..-349 ms -> 3,028-3,058 tok/s. falsified; needs the a-cond set.
- f14. absolute floor check: 4,000 tok/s (8,192 ms) vs perfect-overlap floor 6,203 ms: not physics-forbidden, but the floor excludes dsa bytes and non-gemm compute, so real slack is smaller than it looks.

---

## 10. phase 1..4 engineering plan (ordered by ms/risk, each with an independent bitwise gate)

phase 1 (class a, lowest risk, ~1-2 weeks): l2 port rebalance, l4 repack, l6 od-egress (with the n_mo=1 and n_mo=60 deadlock watchdog test), l3 after confirming the 48-cap origin, l14 qd-tuned nvme, l13 unpack overlap. predicted: warm -242..-349 ms -> **3,028-3,058 tok/s**; cold with l13+l14 -> ~2,890-3,050. gates: bitwise == of every affected output buffer vs the current kernels (the existing `tests/test_npu_4k_fuse.py` numpy oracle harness extended to bitwise, not cos >= 0.9999, which is not sufficient under the strict constraint).

phase 2 (a-cond, bitwise gates, ~2-4 weeks): corrected l1 router (tree refresh + tournament + rt_seq=32768; tie-case oracle tests mandatory), l11 wire the w2+hcwr fuse kernel (bitwise == of fused_out vs current c+f1 composition at b=2048 and b=32768), l5 mix-plane drop (bitwise == on mix_gam reproducing the exact trunc/rsqrtf/pack sequence). predicted additional -880..-1,341 ms -> warm **~3,400-3,700**, cold **~3,200-3,500** (cold target reached here in the conservative case).

phase 3 (a-cond, heavier, ~4-8 weeks): l6d dense scheduling within identical rounding boundaries (target 47-50 tf; abandon if the bitwise gate fails at any tile shape), l12 gdp dma redesign (first establish the limiter with counters; target 45-71 gb/s). predicted additional -750..-1,636 ms -> warm **~3,900-4,150** at the aggressive edge.

phase 4 (decision points, user): l10 cross-phase overlap via new 4-column generators (-0..-801 ms, highest ceiling, highest risk); mode pinning (l15); and the class-b question (q2): if phases 1-3 land conservative, the remaining gap to 4,000 warm (~400-700 ms) is only reachable via rounding-boundary changes (k_blk=256 dense, gdp scan reassociation) that the strict constraint forbids.

predicted ms/tok: baseline 337.6 us/tok; phase 1 -> 327-330; phase 2 -> 295-322; phase 3 aggressive -> 241 us/tok (4,147 tok/s); conservative phase 3 -> 283 us/tok (3,527 tok/s).

rss impact: all levers are on-chip or dma-scheduling; none increases the host resident set materially. l12 chunk changes scale gdp dma buffers linearly with chunk_seq (78.8 mb per dispatch at 2048; 315 mb at 8192) - keep chunk_seq=2048 or account the buffer against the 16.00 gib cap. the warm resident set per the frontier table is already 15.96 gib (dense 5.20 + expert pool 10.30 + kv/gdp/scratch 0.40 + os 0.064); there is ~0.04 gib of slack, so any new host-side buffer must come out of the expert pool.

---

## 11. verification performed for this document

all cpu-only, `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`, `nice -n 19`, `OMP_NUM_THREADS=1`; no `/dev/kfd`, `/dev/accel/accel0` or `/dev/dri/*` opened; no builds; no tracked file edited; no commit/checkout.

| check | result |
|---|---|
| baseline ledger sum | 11,062.1 ms -> 2,962.2 tok/s, matches telemetry exactly |
| byte identities vs telemetry | dense 205.28/205.30, hcwr 65.85/65.85, sparse 68.70/68.70, gdp 43.77/43.8, hc_aux 57.18/57.18, router 2.00/2.00 gb: all reproduce |
| dispatch-count re-derivation from ring formulas | 749/273/102/235/16/4 match telemetry (n_sparse=235 requires the w2_is_4bind path) |
| hc state format | bf16 2 b/elem in dram packets and sram views, confirmed in generator |
| sram capacities | 64,000 b core / 524,288 b memtile budget literals; total 5.95 mib |
| chunk-major residency falsification | computed at chunk = 256/512/1024/2048/8192, net loss at all |
| router p1 hoist | falsified by counterexample from the generator's own algorithm structure |
| cascade vs legacy k-order | structurally different rounding boundaries confirmed in both generators |
| gdp core count | 32 tiles (24+8) confirmed; "24core" name stale |
| dsa top-k | none emitted in the wired generator, confirmed |
| w2 exactness assertion | `p2_outside_max` computed, never asserted: unconfirmed |
| two read-only scan subagents | generator constant extraction, all claims file:line cited or marked unconfirmed |
| stray process check | see final report (verified 0 at end of session) |

not verified (no device access, by constraint): every ms saving projection; all tf/gb/s rate targets; isa tie semantics of `vmax_lt`+`vsel`; hardware bitwise equality of any retiling; the dsa phase's exact dram bytes; the gdp limiter; whether phase b unpack is redundant in the 4-bind cold config; nxp p2_outside_max on real routing data.

---

## 12. open questions / user decisions needed

- q1. bit-exact referent: current pipeline values (adopted here) vs exact bf16 reference (current baseline already fails it, kl 0.0044; every floor rises ~+2,900 ms if bf16 activations are required). this choice changes the headline.
- q2. if phases 1-3 land conservative (~3,500-3,900 warm), is a class-b change (rounding-boundary-moving retiling) acceptable for the last ~400-700 ms, or is the strict ceiling the final answer?
- q3. is phase b unpack redundant when phase c runs 4-bind on raw mxfp4 half-slabs? if yes, cold loses 2,016 ms for free.
- q4. does real routing data give p2_outside_max == 0 for the wired w2 config? if not, the current baseline is already lossy vs its own activations and the reference needs redefining.
- q5. does v6.nc16 define dsa top-2048 attention as math (spec mentions topk=2048 for kv paging)? if yes, a bit-exact dsa lever may exist at larger chunk_seq; if no, dsa has no strict lever.

---

## 13. one-paragraph summary of the physics

the 11,062 ms wall is 442.8 gb of dram traffic plus 337.3 tflop of gemm compute, strictly serialized across seven phases with zero overlap. 73% of the hcwr phase is bf16 hc-state traffic that cannot be compressed (forbidden), resident on-chip (falsified: 5.95 mib sram vs 604 mb of state per layer boundary, and chunk-major reordering costs 8-270x more in weight re-reads than it saves), or fused away (the fusion is already correct). the honest strict-bit-exact program is: fix dma rates and waste (class a, -242..-349 ms), wire the already-existing w2+hcwr fusion kernel and drop recomputable mix planes (-680..-1,011 ms), correct the router algorithm (-100..-165 ms, the #1011 hoist is a correctness bug), and squeeze dense and gdp scheduling within identical rounding boundaries (-750..-1,636 ms). that lands at 3,527 tok/s conservative / 4,147 aggressive warm, and ~3,305 / ~3,844 cold once the 35.72 gb nvme stream and the 2,016 ms serialized unpack are hidden under the warm wall. 4,000 warm is reachable only at the aggressive end of every conditional lever simultaneously; the proven-today subset delivers ~3,030-3,110. cold 3,200 is reached in the conservative stack. anything beyond requires either class-b reassociation (user decision q2) or new 4-column generators for cross-phase overlap.
