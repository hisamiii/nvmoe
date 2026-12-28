# arch research track 03: impeccable drafter architecture, configuration and tuning for 100+ tok/s sustained

date: 2026-12-26. worker: nemo chonk-arch03-drafter-tune (shikigami of seimei). host context: flowz13, AMD Strix Halo gfx1151 (40 CU RDNA3.5 iGPU, LPDDR5X-8000, measured 225-255 GB/s depending on workload) + XDNA2 AIE2P NPU (32 cores, measured 54.7 GB/s stream, 265 us dispatch law) + WD PC SN5000S NVMe (QD=4 peak 4.47 GB/s random) + Zen5 16c/32t, 30 GiB unified RAM, 0 swap, hard 16.00 GiB process RSS cap on the main decode process.

scope rules honored: CPU-only read-only research, HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="", nice -n 19, single-threaded BLAS, no builds, no tracked-file edits, no /dev/kfd or /dev/accel/accel0 opened by this worker, peak RSS of this worker well under 0.8 GiB (largest read was a 12,388 B bin header plus small docs).

verification legend used throughout:
- [measured] = number appears in a repo primary source as a live hardware or compiled-C++ measurement (source cited)
- [modeled] = computed by this worker from measured laws/anchors (formula shown)
- [unverified] = claimed in a source but not re-verified by this worker, or not yet measured anywhere

---

## executive summary and honest verdict

1. the drafter is a parallel block-16 DFlash2 model, not an autoregressive one. one B=16 forward pass produces up to 15 draft positions plus per-position confidences in a single weight stream. on the XDNA2 NPU that pass costs about 3.78 ms for the tlwu Q3_G64 artifact [modeled from the measured AIE2P law T = 265 us + W/54.7 GB/s, results/DFLASH2_PRUNE_SHOOTOUT.md section 4.1].
2. the 3.18 GiB python RSS bug (#1022) is fully root-caused: the python loader unpacks Q3 to float32 (1.58 GiB), materializes a bf16 copy (0.79 GiB), clones the weights again (0.79 GiB), holds the whole 164.85 MiB file via read_bytes, loads the 257.5 MiB selector from a 1.12 GB safetensors, all on top of a torch baseline. predicted HWM about 2.98-3.2 GiB vs measured 3.18 GiB (commit 6bf3226 gate note) and 3.2145 GiB (pack.json rss_final.hwm_gib). the native daemon design eliminates every one of these copies.
3. primary runtime recommendation: a dedicated fd-isolated NPU daemon process (opens /dev/accel/accel0 only, zero pytorch, about 188-205 MiB RSS, lock-free shm + futex IPC at about 50 us round trip) with the main GPU process opening /dev/kfd only. this is not just redline hygiene: the main process already peaks at 15.922 GiB of the 16.00 GiB cap [measured, results/K1_250GBS_FLIGHT.md telemetry], leaving about 78 MiB headroom, so an in-process 164.85 MiB drafter physically does not fit without evicting about 58 expert slots.
4. honest verdict on 100+ tok/s sustained: impossible in the NVMe-cold novel-text regime (measured oracle wall 42.6 tok/s novel CoT and 55.6 tok/s warm repo at K=16, results/frontier_spec_2026.md table 1.1; SSD bus floor 28.2 ms per token of cold reads [measured, K1 flight doc]). achievable in the DRAM-resident batched-verify regime on high-acceptance domains: measured verify-k anchor K=4 = 32.26 ms per step with 124 tok/s at full accept [measured #884 telemetry reused in results/SPEC_BEYOND_SUFFIX_2026.md], and the tlwu drafter's measured pooled greedy acceptance length is 3.481, which maps to about 90-114 tok/s at K=4 depending on the current K=1 floor [modeled]. prose does not reach 100 tok/s in any measured regime (AL 2.855 greedy). 140+ tok/s burst is only reachable on suffix copy spans (measured alpha 10.72 on config.py edits) or at the K=8 full-accept verify ceiling of 149 tok/s [measured #884].
5. target verification stays 100% lossless throughout: acceptance always compares against the target's own argmax or exact Leviathan rejection sampling; the approximate candidate head only changes draft quality, never output correctness.

---

## 1. audit of the existing tlwu Q3_G64 drafter (164.85 MiB)

### 1.1 artifact identity (primary sources: bin header parsed read-only by this worker, models/dflash2-tlwu/dflash2_tlwu_q3.pack.json, models/dflash2-tlwu/README.md, models/dflash2-tlwu/config.json)

- file: models/dflash2-tlwu/dflash2_tlwu_q3.bin, magic DF2P0001, format version 1, JSON header 12,388 B, 78 tensors, 172,857,976 B = 164.85 MiB, sha256 904e0b91dcc7454daf5b6b9f086ae5a2f29b09e3ea7488e76bb7b32c187363cd [measured from file + pack.json]
- quant scheme q3_g64, ffn_dim 6144, reload_drift 0.0 [pack.json]
- pack.json also records the export-time RSS: rss_final.rss_gib 1.835, hwm_gib 3.2145 [measured record, direct evidence for the #1022 bug]

### 1.2 exact architecture (from the bin header config, cross-checked against README and config.json)

| property | value |
|---|---|
| arch | tlwu (DFlash2 draft model), 5 Qwen3-style decoder layers |
| hidden_size | 3072 (equals target; target embedding and lm head are shared, not stored) |
| intermediate_size | 6144 (SiLU-gated SwiGLU) |
| attention | 16 query heads, 2 KV heads (GQA), head_dim 128, q/k RMSNorm |
| position | NeoX RoPE theta 10000 on all layers (no_rope_layers = []) |
| context | sliding_window 2048 on every one of the 5 layers, is_causal true |
| dynamic convs | per-layer kernel_size 2, group_size 16, on both attention and MLP sublayers (attention_conv, mlp_conv), each with kernel_projection [768, 3072] and bf16 base_kernel [2, 2, 3072] |
| block | block_size 16: row 0 = anchor (last committed token embedding), rows 1..15 = mask token id 999, causal within the block; one parallel forward proposes up to 15 draft tokens |
| target features | tap_mode readout: normalized mixer readouts (x_norm inputs) of target sublayers 5, 21, 39, 57 plus the final readout 72, concatenated to 15,360 and projected by fc.weight [3072, 15360] then hidden_norm |
| candidate selector | selector_rank 256, selector_top_k 32; scores a 15 x 32 x 32 lattice of successive candidates (README) |
| vocab | 262,144 (Tekken); mask_token_id 999 |

### 1.3 exact parameter inventory (parsed from the bin header tensor manifest by this worker)

- 46 Q3_G64 tensors (quant code 3): 424,673,280 params. per layer (x5): q_proj [2048, 3072], k_proj [256, 3072], v_proj [256, 3072], o_proj [3072, 2048], gate_proj [6144, 3072], up_proj [6144, 3072], down_proj [3072, 6144], attention_conv.kernel_projection [768, 3072], mlp_conv.kernel_projection [768, 3072]; plus fc.weight [3072, 15360] = 47,185,920 params.
- 32 bf16 tensors (quant code 0): 161,024 params (all RMSNorm weights plus 10 base_kernel [2, 2, 3072]).
- total inside the bin: 424,834,304 params. implied packing 3.2551 bits/param including scales and header.
- the candidate selector is NOT in the bin (tlwu_spec.py docstring: the packed bin excludes it). it lives in models/dflash2-tlwu/model.safetensors (1,119,685,744 B bf16 full checkpoint): candidate_selector.hidden_projection [256, 3072] plus predecessor/successor codebooks [262144, 256] each, about 135.0M params = 257.5 MiB bf16 [shapes per the sibling-checkpoint disassembly table in results/DFLASH2_PRUNE_SHOOTOUT.md section 1.1; tlwu total params about 559.8M, README rounds to 560M, bf16 checkpoint 1.12 GB].
- draft KV cache: 2 KV heads x 128 dim x 2 (K and V) x 2 B x 5 layers = 5,120 B/token bf16; bounded by the 2048 window = 10.0 MiB per request [computed; README states 5,120 B/token and about 11 MiB per request].

### 1.4 Q3_G64 quant format (engine/dflash2_drafter.py lines 296-316 and 404-451)

symmetric signed 3-bit codes in [-4..+3] (stored as q_int = round(w/scale) + 4 in [0..7]), one fp16 scale per 64 weights, 8 codes packed into 3 bytes, one-step LLSQ optimal scale refinement (argmin ||w - s*q||^2), scale rounded to IEEE fp16. storage cost 3 bits + 16 bits/64 = 3.25 bits/param = 0.40625 B/param. norms and base_kernels stay exact bf16. unpack is bit-accurate (unpack_q3_g64_matrix) but returns float32 tensors, which is the RSS bug root cause (section 2).

### 1.5 tap wiring and runtime integration state

- the intended capture: NC16_TAP_CAPTURE with 5 slots. slot 0..3 = x_norm at sublayers 5, 21, 39, 57; slot 4 = final readout (target layer 72), skipped for NO_LOGITS mode. capture via MaybeCaptureTap + tap_copy kernel with tap_valid_mask lifecycle, zero overhead when disabled [tests/test_v6_tlwu_wiring.py section A at 6bf3226].
- wiring code: engine/tlwu_spec.py (599 lines) exists ONLY at commit 6bf3226 on branch feat/v6-tlwu-wire (auto_locate_tlwu_q3, load_tlwu_q3_drafter, PenumbraScreenLmHead, TlwuSpeculativeDriver with ingest_taps/draft/truncate_context, validate_slot4_parity, V6_VERIFY_K_AUDIT, resolve_verify_dispatch). it is not in the main working tree.
- main working tree state at ee6c758 [verified by this worker via grep]: runtime/nc16_decode_step.cc (9,247 lines) contains ZERO tap/capture symbols; kernels/gpu has only nc16_verify_k.loom (v2/v3) and nc16_verify_k_v5.loom (v5). so tap capture and the tlwu wire are feature-branch work not yet on main.
- current production archive is v5: nemo chonk-nano-95b-mxfp4-v5.nc16 (49 GiB) + 1.1 GiB .penumbra sidecar, 14,336 slabs = 39.5113 GiB [results/SPEC_BEYOND_SUFFIX_2026.md header, results/K1_250GBS_FLIGHT.md header]. on v5, native batched verify-k K=4/8/16 exists (nc16_verify_k_v5.loom, IsV5Slab branch; resolve_verify_dispatch(5) = native per 6bf3226).
- on v6.nc16 (feature branches), ALL five verify-k components are missing (V6_VERIFY_K_AUDIT at 6bf3226: SHK2_4W dense linear, DWZ-48 dense w2, HUF_PAIR routed experts, E8M0_SC8 scales, Penumbra lm_head), so v6 verify is sequential K=1 only: bit-exact and rollback-free (rejected drafts are never stepped) but speculation gains nothing until v6 verify-k kernels are built.

### 1.6 measured acceptance rates (models/dflash2-tlwu/README.md; measured on H200 with ONNX Runtime GenAI engine, 15 draft tokens every step, concurrency 4, reasoning effort high, generation to EOS with 8,192-token cap; AL = output tokens / verification steps; T=1.0 uses top-k 20 top-p 0.95)

| dataset | AL sampled T=1.0 | AL greedy T=0 | MTP-3 reference sampled / greedy |
|---|---:|---:|---:|
| GSM8K | 4.085 | 4.434 | 2.538 / 2.648 |
| MATH-500 | 3.116 | 3.479 | 2.554 / 2.703 |
| AIME 2026 | 2.480 | 3.020 | 2.362 / 2.539 |
| HumanEval | 3.081 | 3.475 | 2.398 / 2.615 |
| MBPP | 2.948 | 3.304 | 2.342 / 2.533 |
| MT-Bench | 2.536 | 2.855 | 2.168 / 2.339 |
| all 6 pooled (2,430 calls) | 3.094 | 3.481 | 2.430 / 2.585 |

training provenance (README): on-policy self-distillation on the target's own outputs, 3 stages (from scratch about 1B tokens, long context, coding and agentic), objective = forward KL from the target T=1 distribution over the full vocabulary with position weights exp(-(j-1)/7) plus a candidate-restricted KL for the selector, 512 anchors per sequence, AdamW warmup-stable-decay. decontamination by word 13-grams. this is already DFlash/HASS-style multi-position block training; see section 5.4 for what is still left on the table.

caution: the repo contains a SECOND, distinct DFlash2 checkpoint (models/dflash2-nemochonk, TensorFold namespace: 921.7M params, FFN 12288, 24Q/8KV, window 4096, conv k=4, target layers [0,10,19,29,39] in 40-block space, pruned winner 232.12 MiB in results/DFLASH2_PRUNE_SHOOTOUT.md). its measured numbers (s0..s5 step accuracies, a_B16 about 2.65-3.01, E2E 28.72 tok/s) must not be mixed with the tlwu artifact's numbers (this section). this blueprint audits the tlwu artifact (models/dflash2-tlwu, 560M params, FFN 6144, 16Q/2KV, window 2048, conv k=2, target sublayers [5,21,39,57,72]).

---

## 2. root cause of the 3.18 GiB python RSS bug (#1022) and the fix

### 2.1 the load path (engine/tlwu_spec.py load_tlwu_q3_drafter at 6bf3226 + engine/dflash2_drafter.py)

1. import torch: baseline RSS about 0.3-0.5 GiB depending on build [typical, not re-measured by this worker].
2. load_dflash2_pruned_bin (dflash2_drafter.py line 1020): raw = Path(path).read_bytes() holds the entire 164.85 MiB file in RAM for the whole load, plus a memoryview keeps it alive.
3. per Q3 tensor, unpack_q3_g64_matrix (line 434) builds float32 arrays (q8 float32 code matrix, vals = q8 * scale float32, torch.from_numpy of float32): 424.67M params x 4 B = 1.58 GiB accumulated in the weights dict [computed from the code path].
4. DFlash2Drafter.__init__ (line 512) then does v.to(device, dtype=torch.bfloat16) for every tensor: a second full materialization, 424.83M x 2 B = 0.79 GiB, coexisting with the float32 originals during conversion.
5. back in load_tlwu_q3_drafter: safe_open on the 1.12 GB model.safetensors loads candidate_selector.* bf16 tensors (+0.25 GiB), then dr.clone_weights(include_selector=False) clones the entire core again (+0.79 GiB), then a new DFlash2Drafter(dr.cfg, w, dtype=bf16) re-wraps everything while the old drafter is still referenced.

### 2.2 predicted vs measured peak

phase A (inside load_dflash2_pruned_bin): torch baseline + raw file 0.16 GiB + float32 unpack 1.58 GiB + bf16 copy 0.79 GiB = about 2.88 GiB. phase B (clone + selector + re-wrap): about 2.98 GiB. plus per-tensor unpack temporaries (largest tensor fc.weight 47.2M params creates about 3 transient float32 copies, about 0.5 GiB transient). predicted HWM about 2.98-3.4 GiB [modeled, /tmp/arch_v7/03/model.py section B].

measured evidence, two independent primary records:
- commit 6bf3226 message, gate note: the real 164.85 MiB drafter load works but peaks 3.18 GiB RSS, over the 2.0 GiB cpu redline, so it stays gated off by default (this is the #1022 symptom).
- models/dflash2-tlwu/dflash2_tlwu_q3.pack.json: rss_final.rss_gib = 1.835, hwm_gib = 3.2145, recorded at export time.

root cause statement: the bug is not the 164.85 MiB file. it is (a) float32 upcast on unpack, (b) a full bf16 re-materialization, (c) a full clone, (d) whole-file read_bytes, (e) the 257.5 MiB bf16 selector pulled from a 1.12 GB safetensors, all stacked on a torch runtime baseline. roughly 20x amplification of the artifact size.

### 2.3 the fix (design, implemented in the daemon of section 3)

- parse DF2P0001 with mmap (file-backed pages, no read_bytes copy), read only the 12,388 B header plus per-tensor slices.
- never dequantize on the host: stream the packed Q3 bytes (plus fp16 scales) directly into AIE2P DMA buffers and unpack Q3 to bfp16ebs8 on-tile inside the kernel (the shootout already projects this fused on-tile-unpack kernel; it is flagged there as not yet compiled as one fused xclbin [unverified]).
- no bf16 host materialization, no clone, no torch, no safetensors: the selector is either omitted (v1) or re-packed to 64K-MXFP4 (17.0 MiB) by an offline tool.
- resulting daemon RSS about 188-205 MiB (section 3.4), a 15-17x reduction vs the python path, and the main process RSS is untouched.

---

## 3. primary runtime: fd-isolated NPU daemon (accel0 only, zero pytorch, <= 220 MiB RSS)

### 3.1 process and fd isolation (the hard redline made structural)

- main decode process: opens /dev/kfd only. never opens /dev/accel/accel0.
- drafter daemon (child process, forked before any GPU init or spawned via posix_spawn): opens /dev/accel/accel0 only. never opens /dev/kfd.
- enforcement at startup, both sides: scan /proc/self/fd for the forbidden device node and abort if present; cross-check with fuser /dev/kfd and fuser /dev/accel/accel0 to confirm the other process holds the other device. the repo already has contention-guard helpers to reuse: check_gpu_available_for_live_run (engine/config.py line 232), check_npu_available (line 265), wait_for_npu_available (line 321); note these are cross-process contention guards, not same-process bans, so the /proc/self/fd assert is the new structural piece.
- why the daemon also wins on capacity, not only hygiene: main process peak RSS is 15.922 GiB of the 16.00 GiB cap with 3,628 resident expert slots and 0 KiB swap [measured, results/K1_250GBS_FLIGHT.md live telemetry]. headroom about 78 MiB. an in-process 164.85 MiB drafter cannot fit; it would evict about 58 expert slots (2.86 MiB each) and pay the measured cache tax of +1.58 to +1.66 MiB/tok cold traffic per 100 MiB of drafter RAM [measured curve, results/DFLASH2_PRUNE_SHOOTOUT.md section 2]. the daemon's roughly 0.2 GiB lives outside the capped process, inside the 30 GiB system RAM.

### 3.2 what the daemon executes (parallel block-16 pass, not autoregressive)

per draft round, one fused B=16 pass over the 5 layers:
1. ingest new tap frames into the persistent context KV (fc projection [3072, 15360] -> hidden_norm -> per-layer k/v with k_norm and RoPE, window 2048).
2. forward_block over [emb(anchor), mask x 15] with block-causal attention, dynamic convs (k=2, g=16), GQA attention (16Q/2KV), SwiGLU FFN 6144. all 16 rows batched: every weight is streamed exactly once per pass.
3. emit h_sample [15 x 3072] bf16 for candidate proposal, then (after receiving top-32 candidate ids from the GPU, see 3.3) run the selector lattice walk (or greedy top-1 chain in v1) and return up to 16 draft token ids plus per-position confidence scores and path entropy.

kernel situation [verified by this worker]:
- kernels/npu/nc16_npu_dflash_draft.loom currently implements the smaller DFlash-Nano-80M variant (header: 136,445,952 params, INT4 = 74.93 MiB, bfp16ebs8 = 149.59 MiB, parallel block B=16, K_TILE=256, 32 cores, 6/6 MemTile channels; public entries @nc16_dflash_ffn_up_32core at line 430 and @nc16_dflash_ffn_down_32core at line 2794, MMA primitive @dflash_dense_mma_2x2_k256 at line 7). it is NOT the tlwu D=3072 graph.
- kernels/npu/gen_dflash2_npu.py is the generator for D=3072 5-layer DFlash2 shapes (dense bfp16ebs8 at B=16 and B=8, plus 2:4 sparse QEX at 118 TF peak) and checks fuser /dev/accel/accel0 plus gpu_busy == 0 before live runs. the tlwu shapes (qkv combined N = 2048+256+256 = 2560, o_proj N = 2048, conv N = 768, FFN 6144, fc [3072, 15360]) need a regeneration pass with those dimensions [work item].
- measured AIE2P hardware law [measured live on /dev/accel/accel0, results/DFLASH2_PRUNE_SHOOTOUT.md section 4.1, R^2 = 0.99999, max_abs_err 0.000000 on all 16 kernels]: T_dispatch(W) = 265 us + W_bytes / 54.7 GB/s. B=16 costs the same as B=8 because the NPU is weight-bandwidth bound at B <= 16, so the full block is essentially free per row.

### 3.3 IPC protocol (lock-free shm + futex, about 50 us round trip)

one MAP_SHARED anonymous region (created before fork, or shm_open under /dev/shm), two single-producer single-consumer lock-free rings, futex on 32-bit sequence words at each ring head:

- ring tx (GPU -> NPU):
  - tap frame per committed position: 5 slots x 3072 dims x bf16 = 30,720 B. at 100 tok/s this is 3.07 MB/s of shm traffic [computed], trivial for shared memory.
  - control messages: reset, truncate(keep_len) for rejection rollback, draft_request {anchor_token_id, anchor_pos, anchor embedding row 3072 bf16 = 6 KiB (the daemon does not hold the target embedding table), k_max}.
  - candidate reply after the topk split: cand_ids [16 x 32 int32 = 2 KiB] + unary logits [16 x 32 fp16].
- ring rx (NPU -> GPU):
  - h_sample [16 x 3072 bf16 = 98 KiB] so the GPU can run the candidate topk on its already-resident Penumbra screen.
  - draft_reply {seq, n_valid, ids[16] int32, conf[16] fp16, entropy fp32} = 96 B plus header.
- timing budget [modeled]: futex wake 5-15 us + 30 KiB copy 2-3 us + scheduling = about 50 us per round trip; the topk split adds two extra round trips, about 150 us total per block, fully hidden under PEARL post-verify async (below).
- why the topk split exists: a full-vocab draft lm head cannot fit the daemon budget (Penumbra Q4 screen is 417.33 MB [measured size, K1 flight doc]; even Q3_G64 full-vocab would be about 328 MiB [computed]). the GPU already holds the Penumbra screen resident at 0 extra RAM and measures 1.634 ms min for a full 262,144 x 3,072 screen at 255.4 GB/s [measured, K1 flight doc]; reusing it keeps the daemon small and the candidate quality high (screen min_cos 0.99230 vs exact bf16 [measured, shootout test_5]).

### 3.4 daemon RSS budget (target <= 220 MiB)

| component | MiB | note |
|---|---:|---|
| tlwu Q3_G64 weights (file-backed mmap, streamed) | 164.85 | the artifact itself |
| context KV cache (window 2048, 5 layers, 2 KV heads) | 10.0 | 5,120 B/tok x 2048 |
| activations/scratch for B=16 pass | about 8 | block activations + DMA staging |
| code, stacks, runtime | about 5 | C++20 + xclbin host side |
| subtotal v1 (no selector, greedy top-1 chain) | about 187.9 | fits |
| optional 64K-MXFP4 selector | +17.0 | recovers 99.0% of full-selector acceptance [measured for sibling ckpt, shootout group D+] |
| total v1.1 | about 204.9 | fits <= 220 |
| full-vocab Q3 selector (rejected) | +54.5 | total 239.9, does NOT fit |
| full bf16 selector (rejected) | +257.5 | total about 445, does NOT fit |

multi-request scaling: KV grows 10.0 MiB per additional concurrent request; single-request assumption holds the budget.

### 3.5 block-pass latency budget (per B=16 pass, up to 15 draft positions)

- weight stream: 172.86 MB / 54.7 GB/s = 3.16 ms [modeled from measured law]
- dispatch/launch: 0.265 ms [measured law constant]
- candidate head + selector overhead: about 0.35 ms [anchored to the shootout fused-head term; here the topk runs on the GPU screen, 1.634 ms measured full-vocab, overlapped via the split protocol]
- total: about 3.78 ms per parallel block pass [modeled]. this matches the about 2-4 ms expectation for a block-16 DFlash2 pass on XDNA2. amortized: 252 us per draft position, or about 1.08 ms per accepted token at E[acc] = 3.5, and 0.0 ms exposed on full-accept rounds under PEARL post-verify.
- alternative bfp16ebs8 native-MMA variant: 424.83M params x 1.125 B = 455.8 MiB -> about 9.35 ms per pass [computed]. Q3 streaming wins on bandwidth despite the on-tile unpack; keep Q3_G64.
- DRAM contention honesty: NPU and GPU share the same LPDDR5X on Strix Halo. a 3.8 ms NPU burst at up to 54.7 GB/s does contend with GPU compute if overlapped. schedule draft passes inside GPU-idle windows: main already measures 18.723 ms exposed uring_wait per token on novel NVMe decode [measured, K1 flight doc], which is a natural draft window; contention in that window is about zero. a synchronous draft that overlaps GPU verify steals bandwidth from verify and must be avoided by the scheduler.

### 3.6 PEARL post-verify overlap (hides the draft latency)

- after committing the accepted prefix of block n, the GPU immediately posts draft_request for block n+1 (anchor = last accepted token) while verify of block n runs. on full accept the reply is already waiting: 0.0 us exposed draft latency [design target, runtime/pearl_dflash.h lines 22-24 states the same for the in-process router].
- on partial accept or rejection: GPU sends truncate(keep_len) + the new tap frames; the daemon rolls back its context KV exactly (mirror of dflash2_drafter.truncate_context_kv) and re-drafts; exposed cost about 3.8 ms + 0.05 ms IPC, under 10% of a 40 ms verify step.
- the existing runtime/pearl_dflash.{h,cc} + engine/pearl_dflash.py router already implements the policy layer (suffix first, async DFlash, entropy and break-even gates, Cascade backoff, exact Leviathan verify, GDP rollback) but opens no devices at all [verified by this worker: grep for open//dev/accel/kfd/shm/futex in runtime/pearl_dflash.cc returns nothing; it is a pure router/simulation library with draft times injected as constants]. the daemon replaces the injected constants with real NPU execution and moves NPU fds out of the GPU process.

---

## 4. clean comparison: NPU daemon vs in-process GPU DFlash2 fallback

| dimension | NPU daemon (primary) | in-process GPU fallback (kfd only) |
|---|---|---|
| block-16 pass latency | about 3.78 ms [modeled from measured 54.7 GB/s + 265 us law] | about 2.4-2.6 ms [modeled: weights 164.85 MiB at 237-255 GB/s = 0.68-0.73 ms + Penumbra screen topk 417.33 MB at measured 255.4 GB/s = 1.634 ms] |
| IPC cost | about 50 us per round trip, about 150 us per block with the topk split [modeled] | 0 (same process) |
| main-process RSS impact | 0 (daemon is a separate process, about 188-205 MiB of its own) | does not fit: main peaks 15.922/16.00 GiB [measured], about 78 MiB headroom < 164.85 MiB; evicts about 58 expert slots |
| expert-cache tax | 0 on the main process | +2.6 to +4.0 MiB/tok cold traffic [measured curve +1.58-1.66 MiB/tok per 100 MiB], K=1 drops roughly -1.5% |
| DRAM bandwidth contention | only if scheduled outside GPU-idle windows; about 0 inside the 18.7 ms uring_wait window [measured window] | direct: drafter stream + screen topk steal from concurrent verify on the shared 225-255 GB/s bus |
| TDP/package power | NPU + GPU concurrent raises package power (measured decode mean 24.40 W, peak 66.59 W [K1 flight doc]); scheduler must respect power caps | GPU-only, no extra device power |
| redline compliance | structural: accel0 only in daemon, kfd only in main, asserted via /proc/self/fd | kfd only, compliant, but capacity-blocked today |
| draft quality | identical weights, identical math (bit-exact Q3 unpack on-tile vs host) | identical |
| deployment complexity | higher (second process, shm protocol, rollback sync) | lower (link into the decode process) |

verdict: the GPU fallback is raw-latency competitive (about 2.5 ms vs 3.8 ms per block) but is capacity-blocked on the current 16.00 GiB main process and adds DRAM contention on the critical verify path. the daemon is the primary design; keep the GPU fallback as the degraded mode when the NPU is unavailable, accepting the expert-eviction tax and re-tuning the resident slot count down accordingly.

---

## 5. impeccable drafting configuration and hybrid boosters

### 5.1 confidence-adaptive dynamic K (stop drafting when the path probability dies)

- rule: K = max k such that prod_{j<=k} p_j >= tau_d, evaluated on the confidences the block pass already emits (zero extra cost, all p_1..p_15 arrive in the one parallel pass). pearl router defaults [runtime/pearl_dflash.h lines 87-95]: tau_d = 0.48, min_first_token_prob = 0.50, max_draft_entropy = 0.65, breakeven_margin = 1.01, block 12, max draft 11. frontier research suggests tau_d in 0.42-0.54 [results/frontier_spec_2026.md section 6.1].
- hard-token behavior: shrink to K=1..2 immediately when p_1 < 0.50 or entropy > 0.65, avoiding wasted verify slots (each wasted row costs real NVMe cold reads in regime A).
- easy-span behavior: extend K to 8..15 only while the cumulative path probability stays above tau_d (boilerplate, code scaffolding, JSON schemas, repeated tool-call structures).
- Cascade-style online utility guard with exponential backoff to K=1 when projected throughput falls below break-even [engine/pearl_dflash.py docstring].
- optimal static K from measured verify-k scaling [measured #884 live gfx1151 cold-DRAM, reused in results/SPEC_BEYOND_SUFFIX_2026.md section 2]: K=1 = 29.03 ms, K=4 = 32.26 ms (124 tok/s at full accept), K=8 = 53.69 ms (149 tok/s), K=16 = 107.38 ms (149 tok/s). marginal cost is about 1.1 ms/row at K=4 but about 3.4 ms/row at K=8, while acceptance length saturates near AL about 3.5. therefore the E2E sweet spot is K=4..6 typically, not K=15: at K=4, T about 32-39 ms and E[acc] about 3.0-3.5 gives about 90-110 tok/s [modeled]; at K=8 the same E[acc] over 54-65 ms gives only about 55-65 tok/s. adaptive K should default to a cap of 6 and only exceed it on sustained high-confidence spans.

### 5.2 suffix-automaton / prompt-lookup hybrid fused with tlwu (0 GPU, microseconds)

- tier-1 fast path: OmniSuffix-2026 (runtime/omni_suffix.{h,cc}, engine/omni_suffix.py) with four draft sources: exact session SAM, exact corpus SAM, prompt-to-reply rename-bijection SAM (>= 2 votes), escape-calibrated PPM-C orders 1..4 plus RECAP. measured [results/SPEC_BEYOND_SUFFIX_2026.md sections 4.1-4.2, compiled C++20, 0 bit-exact mismatches]: 5.9-14.0 us/step, 9.0-14.6 MiB RAM, alphas: config.py edit 10.72 (55.3 tok/s), decode_step.cc rename 7.16 (48.8 tok/s), multi-turn refine 2.85 (35.8 tok/s), unseen docs 1.18 (25.5 tok/s), real 28L CoT 1.06 (24.7 tok/s, no regression), adversarial random 1.00 (24.7, no regression). the older SuffixTrie (runtime/suffix_trie.{h,cc}) remains as the minimal fallback: min_match_len 4, adaptive_mult 1.5, breakeven_margin 1.02, min_confidence 0.25, 32 MiB cap, < 50 us/step [runtime/suffix_trie.h lines 40-51].
- arbiter rule (important honesty note from the shootout): blind L >= 4 gating dipped -0.59 tok/s on novel traces because 4-token coincidental matches had lower E[alpha] than the neural draft. the arbiter must compare projected E[tok/s] of the suffix candidate vs the tlwu candidate per step (use E_omni > E_dflash, or require L >= 6), not a fixed length cliff [results/DFLASH2_PRUNE_SHOOTOUT.md section 3 honest note].
- zero-weight ceiling, stated honestly: on 100% novel CoT, zero-weight methods cap at 1.00-1.05x [measured, spec_beyond_suffix section 1]. the neural drafter is required to break 31-35+ tok/s there; the suffix path owns copy/edit/rename spans and multi-turn replay.
- mid-layer truncation booster: cumulative SpecFit + HybridSpec gate (P_path(k) >= lambda* x rem_ms x 0.92) instead of per-layer blind caps: measured +40.7% over the blind cap on high-confidence copy spans (34.9 vs 24.8 tok/s) and -44% M_cold, while preserving K=1 protection on false matches [measured, spec_beyond_suffix section 4.3].
- H-OPT horizon prefetch: emit up to D = 8 lookahead token ids even at K=1 into a < 3.2 MiB tok_id -> M00..M05 prior, 59.99% exact cold-miss precision in compiled C++ [measured, spec_beyond_suffix section 4.3]; feeds the existing QD-tuned SpecPrefetch on main (D=2, 65.4% precision, 71.5% at min=0.12 [measured, K1 flight doc]).

### 5.3 multi-layer tap conditioning and EAGLE-3 style analysis

- the tlwu drafter already conditions on 5 target readouts (x_norm inputs at sublayers 5, 21, 39, 57 plus the final readout 72, concatenated 15,360 -> fc), which is richer than EAGLE-3's low/mid/high 3-layer fusion. the sibling-checkpoint shootout proved tap interpretation dominates acceptance (next_reader_logit_norm alpha 4.562 vs stream0 1.906 vs pos_shift+1 4.266 on coding [measured, DFLASH2_PRUNE_SHOOTOUT.md section 1.2]), so the highest-value tuning action is not more taps but tap correctness: keep tap_mode readout semantics exactly (x_norm inputs, not layer outputs; the README warns an engine passing layer outputs gives the drafter the wrong features) and continuously run validate_slot4_parity (engine/tlwu_spec.py at 6bf3226: argmax(slot4 @ lm_head.T) must equal the target's next greedy token).
- EAGLE-3 wide trees (W=48..60) are killed on this hardware: W=60 explodes cold reads to 6,289.4 MiB/step (1,308.8 ms) and collapses to 4.95 tok/s (0.20x) even at alpha 6.5 [measured C++ simulation, frontier_spec_2026.md sections 1-2]. chain-only drafting, K <= 8 typical.
- self-speculative drafters that run the target's 72-sublayer dense backbone are provably capped at 22.0-22.6 tok/s even at 100% oracle acceptance (dense wall 26.2-29.2 ms/draft) [measured + proof, frontier_spec_2026.md section 4]. the dedicated small drafter is mandatory.

### 5.4 train-time and test-time tuning levers, audited

- multi-step rollout training: already done. the tlwu objective is block-diffusion forward KL over the full vocabulary with position weights exp(-(j-1)/7) plus candidate-restricted KL for the selector, on-policy data (25% greedy, 75% sampled T=1 min-p 0.005), 3 stages including coding and agentic [README]. DFlash/HASS-style position-weighted multi-token training is present; expected remaining gain from re-training is small compared to runtime tuning.
- temperature-calibrated sampling for T > 0: Leviathan verification needs the draft distribution q; at T=0.6-0.8 the draft proposal should sample from a temperature-calibrated q matched to the target T (calibrate per-domain on flowz13 before shipping; the repo flags the same need for its MTP head [frontier_spec_2026.md section 5 caveat]). [work item, unmeasured for tlwu]
- vocab-trimmed draft lm head: rejected by measurement. the 64K shortlist costs -4.0% on s0 and +102 to +384 MiB, covering only 91.4-96.1% of real output tokens; the 0-RAM resident Penumbra Q4_G128 screen (min_cos 0.99230 vs exact bf16) wins at 28.48 vs 28.50 tok/s [measured, DFLASH2_PRUNE_SHOOTOUT.md sections 2-3, sibling ckpt but the head physics is checkpoint-independent]. in the daemon design the screen stays on the GPU and the topk split (section 3.3) reuses it.
- selector quantization: 64K-MXFP4 selector (+17.0 MiB) recovers 99.0% of full-selector acceptance [measured, shootout group D+]; full-vocab Q3 selector (54.5 MiB) does not fit the daemon budget. ship v1 without selector (greedy top-1 chain, about -6% acceptance vs selector per the sibling ablation A0 vs A1 [measured, shootout table 2.1]) and add the 64K selector as v1.1.
- carrying rejected hidden states as draft context (carryover drafting, arXiv:2609.14717) is flagged in the literature audit as a zero-RAM future upgrade [spec_beyond_suffix section 3.2]; not quantified for tlwu [unverified].

---

## 6. domain-by-domain sustained tok/s budget

### 6.1 measured anchors (all primary sources)

- current main K=1 [measured, results/K1_250GBS_FLIGHT.md, branch perf/k1-250gbs-flight merged as ee6c758]: e2e_gpu (0 SSD misses) p50 34.881 ms = 28.67 tok/s, min 33.561 ms = 29.80 tok/s; e2e_nvme (32 novel tokens) p50 49.644 ms = 20.14 tok/s; exposed uring_wait 18.723 ms; SpecPrefetch precision 65.4%.
- verify-k scaling [measured #884 live gfx1151 cold-DRAM, earlier commit 1d1db29, reused in spec_beyond_suffix]: K=1 29.03 ms, K=4 32.26 ms / 124 tok/s full-accept, K=8 53.69 ms / 149 tok/s, K=16 107.38 ms / 149 tok/s.
- NVMe-cold verify step times on v5 [measured C++ Dual-EMA+RLS on real traces, spec_beyond_suffix section 2, 3,650-slot decode]: K=1 40.55 ms, K=2 61.71, K=4 105.47, K=8 182.43 ms; break-even alpha*_E2E: K=2 1.522, K=4 2.601, K=8 4.499.
- SSD physics [measured, K1 flight doc]: M_cold about 125.95 MiB/tok, QD=4 peak 4.47 GB/s, 28.2 ms bus floor per token of cold reads.
- oracle walls [measured C++ conservation, frontier_spec_2026.md table 1.1]: K=16 oracle 42.6 tok/s novel CoT, 55.6 tok/s warm repo.
- tlwu acceptance lengths [measured, README, H200]: section 1.6 table.

### 6.2 regime A: NVMe-cold novel text (the default regime for unseen prompts)

verify is batched (v5 native verify-k) but every draft row pulls cold experts: T_step(K) from the measured v5 table. draft latency hidden by PEARL post-verify; IPC about 50 us.

| domain | AL greedy (tlwu, measured) | E[acc] at K=4 adaptive [modeled cap] | T_step(K=4) measured | sustained tok/s [modeled] | vs K=1 24.7 tok/s |
|---|---:|---:|---:|---:|---:|
| code (HumanEval/MBPP proxy) | 3.475 / 3.304 | about 3.2 | 105.47 ms | about 30 | +22% |
| tool-JSON | unmeasured for tlwu | about 2.8-3.2 (estimate between code and prose) | 105.47 ms | about 27-30 | +9 to +22% |
| CoT/math (GSM8K/MATH/AIME proxy) | 4.434 / 3.479 / 3.020 | about 3.4-3.6 | 105.47 ms | about 32-34 | +30 to +38% |
| prose (MT-Bench proxy) | 2.855 | about 2.6 | 105.47 ms | about 25 | parity |
| pooled | 3.481 | about 3.2 | 105.47 ms | about 30 | +22% |

verdict for regime A: 100 tok/s is impossible. the measured oracle wall is 42.6 tok/s (novel) and 55.6 tok/s (warm) at K=16 with 100% acceptance; the SSD bus floor alone is 28.2 ms per token of cold reads. no drafter architecture changes this; only raising the expert cache hit rate or hiding SSD latency (SpecPrefetch) moves the regime boundary.

### 6.3 regime B: DRAM-resident batched verify (hot experts, warm repo, or SpecPrefetch-hidden SSD)

apply the measured #884 verify-k ratios to the current main K=1 floor of 34.881 ms [modeled scaling: K=4 about 38.8 ms, K=8 about 64.5 ms; the #884 absolute numbers were measured at an earlier 29.03 ms K=1 floor]. draft hidden by PEARL post-verify.

| domain | AL greedy | E[acc] at K=4 [modeled] | T_verify(K=4) [modeled] | sustained tok/s [modeled] | at megakernel floor 25-28 ms K=1 [unverified branch target] |
|---|---:|---:|---:|---:|---:|
| code | 3.475 | about 3.3 | about 38.8 ms | about 85-90 | about 106-118 |
| tool-JSON | unmeasured | about 3.0 | about 38.8 ms | about 77 | about 97-107 |
| CoT/math | 4.434 (GSM8K) | about 3.9 | about 38.8 ms | about 100-114 | about 126-156 |
| prose | 2.855 | about 2.8 | about 38.8 ms | about 72 | about 90-100 |
| pooled | 3.481 | about 3.4 | about 38.8 ms | about 88 | about 110-122 |

verdict for regime B: 100+ tok/s sustained is achievable on code and math/CoT spans (AL >= 3.5 against a about 39 ms verify step needs E[acc] >= 3.9; GSM8K-class spans clear it, code is borderline at the current floor and clears it once the K=1 floor reaches the 25-28 ms megakernel target [unverified on main]). prose does not reach 100 tok/s in any measured or modeled regime (needs E[acc] >= 3.9, has 2.855).

### 6.4 required acceptance lengths for 100 and 140 tok/s (the budget equation)

throughput = E[tokens per step] / T_step. required E[acc]:

| T_step | for 100 tok/s | for 140 tok/s |
|---:|---:|---:|
| 32.26 ms (measured K=4 verify, #884) | 3.23 | 4.52 |
| 38.8 ms (modeled K=4 at current floor) | 3.88 | 5.43 |
| 40 ms | 4.00 | 5.60 |
| 53.69 ms (measured K=8 verify, #884) | 5.37 | 7.52 |
| 105.47 ms (measured K=4 NVMe-cold) | 10.55 | 14.77 (impossible, AL caps near 4.4) |

140+ tok/s burst: only via (a) suffix copy spans with measured alpha up to 10.72 (config.py edits) verified in small batched K, or (b) the measured K=8 full-accept verify ceiling of 149 tok/s. both are burst regimes, not sustained averages [modeled from measured anchors].

### 6.5 greedy (T=0) vs sampled (T=0.6-0.8)

- T=0: use the greedy AL column (section 1.6). acceptance is exact argmax comparison, bit-exact output.
- T=1.0 measured column exists (top-k 20, top-p 0.95): pooled AL drops 3.481 -> 3.094 (-11%).
- T=0.6-0.8: no direct measurement exists for tlwu [unverified]. modeled interpolation: AL sits between the greedy and T=1.0 columns, expect roughly greedy minus 0.1-0.4 depending on domain entropy; throughput scales proportionally (about -3 to -11% vs greedy). verification remains exact Leviathan rejection sampling with Xoshiro256++ PRNG rollback, so the output distribution is preserved bit-exactly (lossless) at any T; only the acceptance rate changes. the draft proposal must sample from a temperature-calibrated q (section 5.4).

---

## 7. lossless verification guarantees (non-negotiable)

1. acceptance always compares draft tokens against the target model's own argmax (greedy) or exact Leviathan rejection sampling (sampled); the candidate lm head (Penumbra Q4 screen, min_cos 0.99230) and the Q3_G64 drafter weights only affect draft quality, never output correctness [engine/tlwu_spec.py docstring at 6bf3226; measured parity, shootout test_5/test_6].
2. v5 archive (current production): native batched verify-k K=4/8/16 exists (nc16_verify_k_v5.loom, IsV5Slab dispatch) [verified by file listing + resolve_verify_dispatch(5) = native at 6bf3226].
3. v6 archive (feature branches): all multi-token verify kernels missing (V6_VERIFY_K_AUDIT); sequential K=1 verify is bit-exact by construction and rollback-free (rejected drafts are never stepped) but speculation is throughput-neutral there until v6 verify-k kernels are built [work item].
4. daemon rollback: on rejection the GPU sends truncate(keep_len); the daemon drops context KV rows beyond keep_len exactly (mirror of truncate_context_kv); target-side GDP recurrent state rollback stays on the GPU and is verified memcmp == 0 in the existing test suite [measured, shootout test_6: 40/40 rollbacks].
5. no tree verification wider than the measured break-even: wide trees are killed by M_cold (section 5.3); the arbiter enforces E[alpha] > alpha*_E2E(K) x breakeven_margin before any multi-token verify [runtime/suffix_trie.cc lines 1021-1055].

---

## 8. ordered work items (prerequisites first)

1. bring tap capture to main: port MaybeCaptureTap / tap_copy / read_taps / tap_valid_mask from feat/v6-tlwu-wire (6bf3226, capture originally wired at 071000c) or re-implement; main at ee6c758 has zero tap symbols [verified]. without taps the daemon has no input features.
2. implement the daemon: C++20, DF2P0001 mmap parser, shm + futex rings per section 3.3, /proc/self/fd isolation asserts, RSS HWM self-check <= 220 MiB.
3. regenerate AIE2P kernels for the tlwu shapes via kernels/npu/gen_dflash2_npu.py (qkv N=2560, o N=2048, conv N=768, FFN 6144, fc [3072,15360]) and compile the fused single-dispatch 5-layer Q3 on-tile-unpack graph (currently only projected, not compiled [shootout section 6 honest note]).
4. offline-pack the 64K-MXFP4 selector (17.0 MiB) for daemon v1.1; ship v1 without selector first.
5. wire the PEARL post-verify scheduler + OmniSuffix arbiter (E_omni > E_dflash comparison, not a blind L >= 4 cliff) + adaptive K (tau_d 0.48, entropy 0.65, first-token 0.50) + Cascade backoff, reusing runtime/pearl_dflash.{h,cc} policy code.
6. if targeting v6.nc16: build the five missing v6 verify-k kernels first (audit table at 6bf3226); until then v6 speculation is sequential and pointless.
7. live calibration gates before shipping anything: per-token p_max vs accept on flowz13 for tau_d tuning (30-min check, same style as the repo's Tier-1 gate), daemon RSS HWM measurement, IPC round-trip measurement vs the 50 us target, and a 4-domain E2E run (code, tool-JSON, CoT, prose) at T=0 and T=0.7 against the section 6 tables.

---

## 9. claim verification ledger and not-exercised list

measured by this worker directly (CPU-only, read-only): bin header parse (tensor inventory, config, sizes), pack.json RSS records, grep-verified absence of tap symbols and v6 verify-k kernels on main, presence of v5 verify-k loom files, pearl_dflash.cc device-free status, all repo doc numbers quoted above as [measured] are quoted from repo primary sources, not re-measured by this worker on hardware.

modeled by this worker (formulas in /tmp/arch_v7/03/model.py): python loader HWM prediction (2.98-3.4 GiB), NPU block-pass latency (3.78 ms), GPU fallback block latency (2.4-2.6 ms), daemon RSS budgets, IPC timing (50 us), all regime A/B throughput cells, T=0.6-0.8 AL interpolation, verify-k ratio scaling to the current 34.881 ms floor.

unverified / not exercised by this worker:
- no GPU or NPU device was opened; every hardware number is quoted from repo primary sources or modeled from measured laws
- the daemon, the shm protocol, and the fused Q3 on-tile-unpack AIE2P kernel do not exist yet (design only)
- tlwu acceptance lengths are H200/ORT-GenAI measurements from the README, not re-measured on flowz13; per-step alpha at steps 1..K for tlwu on flowz13 does not exist in the repo
- tool-JSON domain AL for tlwu is unmeasured (estimated between code and prose)
- T=0.6-0.8 acceptance is interpolated, not measured
- the 25-28 ms megakernel K=1 floor is a branch target name, not a measured main-branch number
- the speclogs research child was interrupted after 35+ minutes without returning; its assigned scans (scripts/probe_frontier_spec.py, scripts/bench_spec_beyond_suffix.py internals, results/floor_v2_frontier.md) were covered only partially by this worker's direct reads of the four results docs
- issue #1022 itself is not in this repo (grep for 1022/3.18 found only unrelated numbers); the 3.18 GiB figure is evidenced by the 6bf3226 commit gate note and pack.json hwm_gib 3.2145

not exercised: live NPU draft pass, live GPU fallback pass, daemon IPC, adaptive-K E2E runs, T>0 Leviathan runs with tlwu, v6 verify path, multi-request daemon KV scaling, suffix+tlwu arbiter E2E, megakernel-floor regime B numbers.
