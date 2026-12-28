# Arch Research Track 09: Sustained 100 tok/s Host Physics (Thermals, APU TDP, SN5000S QLC Steady-State and Serving)

Worker: `nemochonk-arch09-sustained-phys` (summoned by seimei). Machine: `flowz13` (ROG Flow Z13 GZ302EA, Strix Halo `gfx1151`, Gentoo/OpenRC, niri).
Mode: CPU-only, read-only research. `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""` on every command, `nice -n 19`, `OMP/MKL/OPENBLAS_NUM_THREADS=1`, no builds, no `/dev/kfd`, no `/dev/accel/accel0`, zero `/sys` writes, zero `powercfg` runs. All hardware numbers below are passive sysfs/hwmon reads or repo primary sources; anything modeled rather than measured is marked `[model]` and anything not verifiable from here is marked `unverified`.

## Primary sources read (pinned commits, full text)

- `git show 7a0feca:serve/server.py` (1,296 lines) and `git show 7a0feca:serve/telemetry.py` (301 lines)
- `git show 06f23d2:results/IOURING_PREFETCH_SIM_REPORT.md` (412 lines)
- `git show d651acc:results/NPU_4K_LEAK_BLUEPRINT.md` (616 lines)
- Working-tree results docs cited inline: `results/ssd_floor_research.md`, `results/K1_250GBS_FLIGHT.md`, `results/k1_60_r3_disassembly.md`, `results/frontier_synthesis_v5.md`, `results/frontier_spec_2026.md`, `results/algo_papers_playbook.md`, `results/npu_dsa_frontier.md`
- Live passive reads: `lscpu`, `/sys/class/hwmon/hwmon{4,5,7,12}/*`, `/sys/block/nvme0n1/queue/*`, `/sys/block/nvme0n1/device/model`

Note on process: two read-only research subagents were spawned for the large sources; both were denied by the session approval policy on `git show` and extracted nothing. All sources were then read directly in this session. No fact below comes from a subagent.

## 0. Verified hardware ground truth (passive reads taken this session)

| Quantity | Value | Source |
|---|---|---|
| CPU | AMD Ryzen AI MAX+ 395, 16c/32t Zen5, family 26 model 112, max 5187.5 MHz, L3 64 MiB | `lscpu` |
| APU power (idle, now) | `power1_average` = 11.229 W (amdgpu PPT), edge 37 C, sclk 603 MHz | `/sys/class/hwmon/hwmon12` |
| CPU temp (idle, now) | Tctl 48.25 C | `/sys/class/hwmon/hwmon5` |
| NVMe | WD PC SN5000S SDEQTSJ-1T00-1002, 1 TB (2,000,409,264 sectors) | `/sys/block/nvme0n1/device/model` |
| NVMe temps (idle, now) | Composite 28.85 C (max 83.85 C, crit 87.85 C), Sensor 1 32.85 C, Sensor 2 28.85 C | `/sys/class/hwmon/hwmon4` |
| Fans (now) | cpu_fan 8800 rpm, gpu_fan 8800 rpm | `/sys/class/hwmon/hwmon7` |
| NVMe queue | scheduler `none` (active), `nr_requests=1023`, `nomerges=0`, `read_ahead_kb=1024`, `max_sectors_kb=512`, `max_hw_sectors_kb=512`, `optimal_io_size=524288`, `minimum_io_size=65536`, `rq_affinity=1`, `io_poll=0`, `add_random=0`, `write_cache=write back` | `/sys/block/nvme0n1/queue/*` |
| Power envelope | SPL=80 W, STAPM=94.4 W, FAST=160 W, SLOW=130 W, APU=130 W, TCTL=95 C, max fans, DPM=auto | user-verified via `powercfg work` earlier; NOT re-run here (read-only rule) |
| nvme-cli | not installed; NVMe power-state descriptors (PSD0..n watts) could not be read | `which nvme` empty |

Model ground truth (from repo primary sources): NemoChonk-Nano-95B, 72-sublayer dense backbone RAM-resident (5.881 GiB live `.nc16` v3, 7.81 GiB raw BF16), 28 MoE layers x 512 routed experts = 14,336 experts on NVMe (43.496 GiB MXFP4 v3), top-10 routing = 280 expert slabs per token, slab = 2,943,000 B = 2.807 MiB (back-solved in the io_uring sim from published (hit%, MiB/tok) pairs), Q3_G64 lm_head, total `.nc16` v3 = 53.046 GiB. Expert cache ~10.1-10.55 GiB inside the 16.00 GiB hard RSS cap (`HARD_RSS_CAP_GIB=16.0`, `WARN_RSS_GIB=14.0` in `telemetry.py`).

All-cold decode traffic = 280 x 2.807 = **785.96 MiB/tok**. This is the base the whole NVMe frontier hangs on, and it matches the sim's own back-solve (`280 x 0.0841 x 2.807 = 66.1 MiB` at Belady 91.59%).

## 1. Shared APU TDP power budget at 100 tok/s

### 1.1 The envelope

SPL 80 W sustained / STAPM 94.4 W is a single shared package budget: Zen5 cores, 40 RDNA3.5 CUs, LPDDR5X-8000 PHY, XDNA2 NPU and the NVMe root complex all draw from it. Measured idle APU PPT is 11.2 W, so the usable dynamic budget is roughly 69 W (SPL) to 83 W (STAPM) above idle.

### 1.2 Phase model at 100 tok/s (10 ms/tok), with the corrected drafter placement

Correction applied per dispatcher: the `tlwu` DFlash2 drafter runs on the **XDNA2 NPU** (`kernels/npu/nc16_npu_dflash_draft.loom`, dedicated FD-isolated `accel0` process, parallel block-16 in ~2-4 ms), not on CPU and not on GPU by default. Watts below are `[model]` except where a repo measurement exists; no load could be generated in read-only mode, so per-rail load watts are modeled from repo-measured classes plus standard part energetics, not measured on this session.

| Phase | NPU | GPU (gfx1151) | DRAM | NVMe | CPU | Total APU |
|---|---|---|---|---|---|---|
| A: NPU DFlash2 draft, block-16 (2-4 ms) | 10-15 W (repo-measured XDNA2 class, `algo_papers_playbook.md` §262, §303) | ~11 W idle (measured) | 15-35 GB/s (repo: NPU prefill reads) | 1-2 W idle `[model]` | 3-5 W (1-2 threads) | ~26-38 W |
| B: GPU verify-K (K=4..8) | 0-2 W | 35-55 W `[model]` (repo anchor: GPU prefill measured 123 W at full CU tilt; n=1 decode is bandwidth-bound so CUs idle-wait) | 180-255 GB/s bursts (repo-measured) | 3-5 W `[model]` at 4-6 GB/s (unverified: no PSD read possible) | 3-8 W | ~45-70 W |
| C: overlapped, NPU draft during GPU NVMe-wait | 10-15 W | 15-25 W (repo: gfx1151 decode is `0 GB/s` DRAM during NVMe waits) | 15-35 GB/s NPU + ~0 GPU | 3-5 W | 3-8 W | ~31-53 W |
| BAD: phase B + multi-thread CPU drafting | 0-2 W | 35-55 W | 180-255 GB/s | 3-5 W | 40-70 W `[model]` (16 Zen5 cores) | **85-140 W, over STAPM 94.4 W** |

### 1.3 The critical insight, quantified

1. **CPU spinning is directly subtracted from GPU SCLK.** Every watt a CPU drafter or spin-wait burns inside the 80-94.4 W envelope is a watt the GPU cannot use, and `gfx1151` decode is bandwidth/SCLK-sensitive. Observed on this machine (task ground truth): sibling CPU workers at host load 51-60 pushed `v6` from 30.2 ms to 55-57 ms per token, a **1.82-1.89x slowdown**. Back-solving the phase model: a ~1.85x SCLK-linked slowdown implies the GPU was left with roughly half its required power, i.e. the CPU side was drawing ~40-50 W. That matches 16 Zen5 cores at load, and it matches the BAD row above crossing STAPM.
2. **The fix is structural, not tunable:** keep CPU at < 1-2 threads with `completion_spin_ns=0` / `NC16_HAL_SPIN_US=0` (repo already runs `completion_spin_ns=0`, `algo_papers_playbook.md` §259), move all drafting to the NPU (DFlash2) or to zero-weight SuffixDecoding, and never run SQPOLL (see 2.4: empirically slower here AND it pins a spinning kernel thread inside the same TDP).
3. **Alternating vs overlapped phases:** sequential A-then-B peaks at ~45-70 W (phase B) and leaves DRAM idle during A; overlapped C keeps the package at ~31-53 W and fills the GPU's NVMe-wait windows (where DRAM is at 0 GB/s) with NPU draft traffic at 15-35 GB/s. Repo evidence for the overlap win: `algo_papers_playbook.md` rank #10 (concurrent XDNA2 prefill + RDNA3.5 decode + priority NVMe, `0` duplicate weight buffers across `/dev/kfd` and `/dev/accel0`) and §262 (NPU prefill is compute-dense at 10-15 W and 15-35 GB/s, GPU decode is bandwidth-bursty at 180-237 GB/s with 0 GB/s during waits; running NPU bursts during GPU NVMe waits keeps package power smooth inside the envelope). Overlapped C is the recommended steady-state shape for sustained 100 tok/s: it never approaches SPL 80 W, so STAPM never engages and GPU SCLK stays pinned.
4. **NPU prefill leaves DRAM headroom:** `NPU_4K_LEAK_BLUEPRINT.md` measures the fastest NPU kernel on this part at 71.38 GB/s (`hc_aux`) and typical dense at 38-39 GB/s, i.e. NPU prefill uses 15-28% of the 256 GB/s wire. Concurrent NPU prefill of the next turn during GPU decode is therefore DRAM-feasible, not just power-feasible.

### 1.4 What is NOT known

Per-rail load watts (GPU CUs vs DRAM PHY vs NPU vs NVMe) were not measurable in read-only mode: `amdgpu power1_average` reports package PPT only, `nvme-cli` is absent so SN5000S power-state watts are `unverified`, and no load was generated. All load-watt figures in 1.2 are `[model]`. The 1.82-1.89x contention slowdown and the 11.2 W idle are measured; the watt split behind them is back-solved.

## 2. SN5000S steady-state read and thermal physics at 100 tok/s

### 2.1 The frontier equation

sustained_GB/s = tok/s x 785.96 MiB/tok x (1 - byte_hit_rate) / verify_K_sharing_s x 1.048576/1000.

At 100 tok/s the all-cold rate is 82.4 GB/s, so every percentage point of byte hit rate is worth ~0.82 GB/s. The user's arithmetic is confirmed against repo primary data (their 12.8 / 7.8 / 4.7 GB/s at 84 / 90 / 94% used MiB~MB rounding; repo-exact values below):

| Byte hit rate | MiB/tok cold | GB/s needed at 100 tok/s | Verdict vs 6.86 burst | Max tok/s @ 6.86 | Max tok/s @ 6.38 | Max tok/s @ 6.0 | Max tok/s @ 5.2 (measured thermal) |
|---|---|---|---|---|---|---|---|
| 83.72% (live `V5DualEmaRls`, repo) | 127.8 | 13.40 | impossible | 51.1 | 47.6 | 44.7 | 38.8 |
| 84% | 125.8 | 13.19 | impossible | 52.0 | 48.4 | 45.5 | 39.4 |
| 90% | 78.6 | 8.24 | still over | 83.2 | 77.4 | 72.8 | 63.1 |
| 91.59% (Belady OPT @ 3,596 slots, repo) | 66.1 | 6.93 | over sustained, under burst | 99.0 | 92.1 | 86.6 | 75.0 |
| 94% | 47.2 | 4.94 | feasible | 138.7 | 129.0 | 121.3 | 105.2 |
| 93.72% | 49.4 | 5.18 | feasible sustained | 132.5 | 123.3 | 115.9 | 100.5 |

Repo anchors reproduced exactly by this equation: 122.4 MiB/tok -> 49.7 tok/s @ 6.38 GB/s and 166.15 MiB/tok -> 36.62 tok/s @ 6.38 GB/s (`ssd_floor_research.md`).

### 2.2 The exact (hit_rate, verify_K_sharing) frontier for sustained <= 6.0 GB/s at 100 tok/s

Minimum byte hit rate required, as a function of cross-token expert-union sharing factor s:

| Sharing s | Min hit @ 6.86 burst | Min hit @ 6.38 live | Min hit @ 6.0 sustained | Min hit @ 5.2 thermal-measured |
|---|---|---|---|---|
| 1 (K=1, no sharing) | 91.68% | 92.26% | **92.72%** | **93.69%** |
| 2 | 83.35% | 84.52% | 85.44% | 87.38% |
| 4 | 66.70% | 69.03% | 70.88% | 74.76% |
| 8 | 33.41% | 38.07% | 41.76% | 49.52% |

**Stop-and-verify result on verify-K sharing:** for novel tokens, routing is near-independent across tokens, so the expert union barely shrinks. Random-routing union model (10 of 512 per layer per token): s(K=4)=1.03, s(K=8)=1.07, s(K=16)=1.16, s(K=32)=1.34. Verify-K therefore does **not** rescue NVMe bytes on novel CoT; it rescues DRAM (dense-backbone amortization, section 4) and step count. Real sharing only appears on correlated spans: the repo's own 128-token real code window touches 50.8% of all 14,336 experts (7,283 experts, 56.9/token vs 280), i.e. s=4.92, which is the SuffixDecoding copy/edit regime where the s=4 row applies and 100 tok/s needs only ~71-75% byte hit.

**Hard mathematical minimum for sustained 100 tok/s on novel tokens:** byte hit rate >= **93.7%** (49.6 MiB/tok) against the repo-measured 5.2 GB/s thermal ceiling, or >= 92.7% (57.2 MiB/tok) against a 6.0 GB/s sustained assumption. Belady OPT at the current ~10.1 GiB cache (3,596 slots) reaches only 91.59% (66.1 MiB/tok), which caps sustained novel decode at **75-87 tok/s**, not 100. Closing the gap needs ~+1 GiB of effective cache (repo miss-curve slope: -16 MiB/tok per GiB-equivalent, `algo_papers_playbook.md` §100: 9.2->13.2 GiB pool = 165->101 MiB/tok), which does not fit inside 16.00 GiB together with the 5.25-5.88 GiB dense backbone, KV, RLS working set (36.81 MiB) and staging, unless dense shrinks further (NC16-v4/v5 dense fixes) or the workload is correlated-span dominated.

### 2.3 Thermal soak: the multi-minute reality

Repo-measured SN5000S behavior (`ssd_floor_research.md` §192): over >100 GB continuous reads the drive sustains **~5.2 GB/s with dips to 0.7 GB/s during pSLC fold**; Sensor 1 rises 35 -> 75 C over 150 GB continuous reads (~10% throttle); a single 24-30 GiB prefill stays <60 C at full 6.0-6.2 GB/s. Live idle temps this session: Composite 28.85 C, Sensor 1 32.85 C (max 83.85 C, crit 87.85 C).

At 100 tok/s the drive reads 4.9-5.7 GB/s depending on hit rate, i.e. **150 GB in 26-31 s and 1.6-1.9 TB in 5 minutes**. A multi-minute 100 tok/s session therefore spends essentially its entire life inside the measured throttle regime: plan on **5.0-5.2 GB/s sustained average with 0.7 GB/s fold dips**, not 6.0. The 6.0 GB/s "thermal-safe" figure in the tasking is optimistic for multi-minute sessions; it is only safe for single-prefill bursts (<60 C). Latency effect of a fold dip: at 49.6 MiB/tok, a 0.7 GB/s dip stretches one token's cold reads from ~10 ms to ~70 ms; with verify-K batching the dip is amortized over K tokens but still visible as a p99 spike. This is the single biggest sustained-latency risk on the NVMe side.

### 2.4 Queue, read-ahead, and io_uring findings (measured + repo)

- Queue today: `scheduler=none`, `nr_requests=1023`, `nomerges=0`, `read_ahead_kb=1024`, `max_sectors_kb=512`. A 2.94 MB slab read is split by blk-mq into 6 x 512 KiB NVMe commands (repo-measured, `ssd_floor_research.md` §191); explicit 512K/256K userspace splits give 0.0% delta, so leave `max_sectors_kb=512` alone.
- Device bandwidth curve (repo-fitted to live anchors): B(q) = 6.858 q/(q+0.7403) GB/s; QD=1 -> 3.94, QD=4 -> 5.786, QD=64 -> 6.39 GB/s. The live decode loop sits at QD~1 (effective 3.10 GB/s, 45% of capability) because it issues ~1.6 slab reads per layer and waits; keeping the queue fed is a scheduling problem (cross-layer gate depth 2-4), not a predictor problem.
- `read_ahead_kb=1024` is irrelevant for the `O_DIRECT` slab path (bypasses page cache) and mildly harmful for buffered metadata reads; no change recommended, but do not rely on readahead for expert slabs.
- `nomerges=0` is fine: merging helps the 6x512K split slabs coalesce at the queue layer.
- **SQPOLL: falsified on this box.** Repo ledger (`ssd_floor_research.md` §29): `IOPOLL` returns `-EOPNOTSUPP`, `SQPOLL` is slower, multi-ring is slower on sequential. Independently of the benchmark, SQPOLL pins a spinning kernel thread that burns CPU watts inside the shared 80-94.4 W STAPM envelope (section 1.3): doubly bad here. Use plain `io_uring` with `O_DIRECT`, demand-first SQ priority (`UringPriorityQueue`), and registered buffers within the raised `RLIMIT_MEMLOCK` (repo trap: host `RLIMIT_MEMLOCK=8 MiB` blocks >8 MiB registrations unless raised; the 6 MiB streaming ring solves it cleanly).
- Prefetch verdict (io_uring sim, real 28L traces): token-lookahead prefetchers all lose (best realistic arm 11.9 ms vs 11.2 ms baseline; head precision collapses to 3.3% because 83.9% of true experts are already resident; staging RAM costs cache slots 1:1). What wins is **cross-layer same-token gate depth**: depth 2 = -6.0 ms, depth 4 = -6.5 ms vs a zero-lookahead system, but only -0.5 to -0.9 ms marginal vs the live depth-2 baseline. Any shipped prefetcher must be bandwidth-cancellable (`pf_issued <= demand_misses`); `coact_d4` shows over-issuing takes I/O from 128 to 248 MiB/tok and wait from 11.2 to 23.6 ms.
- SpecPrefetch (live, `K1_250GBS_FLIGHT.md`): 65.4% precision (71.5% at min=0.12), exposed `uring_wait` 18.7 ms at 7.05 GB/s effective over the wait window.

## 3. Multi-turn agentic serving and prefix-cache architecture

### 3.1 What the server at `7a0feca` actually does

- `ExactPrefixCache` (`server.py` §292): server-side hook, `max_entries=256`, `min_match_tokens=1`, exact token-id LCP lookup (linear scan over <=256 entries), `record()` accounts hit/miss, `invalidate(prefix_ids)` drops every entry starting with the prefix. It tracks prefixes and reports `prefix_matched`; **the engine performs the actual KV/GDP restore** when called with `use_prefix_cache=True` (radix checkpoints on the real engine). The hook is a lookup + invalidation layer, not the cache.
- Single decode lock (`_gen_lock`) serializes all generation; `queue_slots=4` waiters, `queue_timeout_s=60` then fail-fast 429; client disconnect unwinds through `finally` and releases the lock, so it cannot wedge.
- `prepare()` runs `rss_guard.check()` and returns 503 `rss_cap_exceeded` over the 16.00 GiB cap; `/health` reports `vm_rss_gib`, `vm_hwm_gib`, `peak_rss_gib`, `swap_zero`; `/v1/stats` reports `prefill_tok_s`, `decode_tok_s`, `decode_ms_tok`, `ssd_misses`, `cache_hit_pct` (prefix hook hit% or engine `rls_hit_rate`), `draft_al` (accepted draft tokens per verify step), `gpu_submits`, `speculative_active`, `prefix_cache` stats, full `requests` telemetry aggregate, and engine fields (`backend`, `draft_mode`, `suffix_spec_enabled`, `npu_prefill_mode`, `nc16_version`, `rls_hit_rate`, `k_decode`).
- Telemetry (`telemetry.py`): per-request `ttft_ms`, `prefill_ms`, `prefill_tok_s`, `decode_ms`, `decode_tok_s`, `decode_ms_tok`, `ssd_misses`, `draft_steps/drafted/accepted`, `suffix_spec_active`, `prefix_cache_hit`, `npu_prefill_used`, `peak_rss_gib`. `draft_al` is null until a speculative request has run.

### 3.2 GDP + DSA prefix-checkpoint design for < 50 ms multi-turn TTFT

Mechanism (repo-measured, `ssd_floor_research.md` rank 3, `runtime/prefix_ckpt.cc`): a **15.1 MiB checkpoint** captures the exact 36-layer GDP recurrent state + DSA page table and restores in **2.5 ms**; only suffix cold experts are read (`L_new = 1..512`). Because GDP state is recurrent, checkpoint cost is constant per checkpoint, not per token: a checkpoint every N tokens costs 15.1 MiB each regardless of N.

Design:
1. Checkpoint at every turn boundary (and optionally every N=256 tokens inside long generations), keyed by exact token-id prefix, mirroring `ExactPrefixCache` semantics so `invalidate_prefix` on file edits drops dependent checkpoints (repo context changes invalidate the prefix, correctly).
2. RAM budget: 15.1 MiB per checkpoint. 8 hot checkpoints = 120.8 MiB = 43 expert-cache slots of 3,596 (1.2% of cache, ~+0.7 MiB/tok on the miss curve at the -16 MiB/tok per GiB slope). Keep checkpoints LRU-evicted per active session; spill cold ones to NVMe (15.1 MiB at 5-6 GB/s = ~2.5-3 ms extra restore, still cheap).
3. TTFT model: TTFT(L_new) = 2.5 ms restore + suffix prefill. At NPU warm prefill 3,039 tok/s (`NPU_4K_LEAK_BLUEPRINT.md`) the < 50 ms frontier is **L_new <= ~144 tokens warm, ~123 cold-compute-bound**. BUT repo-measured cold-suffix TTFT is far worse than compute-bound: 0.025 s at L_new=1, 1.13 s at L_new=128, 2.32 s at L_new=512 (`ssd_floor_research.md`), because cold suffix expert reads are SSD-bound, not NPU-bound. Honest conclusion: **< 50 ms TTFT is achievable only when the suffix experts are warm** (multi-turn same-repo sessions, which is exactly the 85-98% shared-prefix agentic case) **and L_new <= ~128**; cold suffixes scale at ~1.1-2.3 s per 128-512 tokens regardless of checkpointing. Agent-turn TTFT with checkpoints measured at 1.13-2.86 s for L_new=128..1024 (`frontier_synthesis_v5.md` P4).
4. Server integration: the existing hook already computes `prefix_matched` and passes `use_prefix_cache` to the engine; what is missing server-side is (a) checkpoint-slot accounting inside the 16.00 GiB RSS guard (checkpoints must be charged against the cap like the 36.81 MiB RLS set is), and (b) exposing `cached_tokens`/restore ms in `/v1/stats` (already partially there via `cached_tokens` and `prefix_cache_hit`). No server redesign needed; the engine-side radix checkpoint is the real cache.

### 3.3 batch=1 burst vs batch=2..4 concurrent serving

- The server serializes decode on one lock, so batch=2..4 requests **queue** (up to 4 waiters, 60 s, then 429); they do not decode in parallel. Aggregate throughput gain must come from engine-level verify-K batching or cross-request cache sharing, not from the HTTP layer.
- DRAM is the shared wall: live K=1 GPU-only decode measures 34.88 ms p50 = 28.67 tok/s (`K1_250GBS_FLIGHT.md`, 0 SSD misses) with DRAM bursts at 180-237 GB/s against a 256 GB/s wire. Batch=2 doubles per-step DRAM traffic, so aggregate scaling is sublinear once bursts saturate the wire; expect queueing latency to dominate any gain.
- The real concurrency win is asymmetric: overlap NPU prefill of request B's next turn during request A's GPU decode NVMe-wait windows (section 1.3 phase C), and share the expert cache across requests working the same repo (byte hit rate rises for everyone; the cache is content-addressed by expert id, not by request).
- Burst vs sustained: repo-measured tight hot bursts reach 80-118+ tok/s (`frontier_synthesis_v5.md` P3) and the tasking cites 140+ tok/s batch=1 bursts; these are short-window cache-hot numbers. Sustained multi-minute novel decode at the measured 5.2 GB/s thermal ceiling caps at 75-87 tok/s even with Belady OPT (section 2.2). The 100 tok/s target is a burst/cache-hot number today, not a sustained novel-token number.

## 4. The sustained 100 tok/s verdict

Two independent walls, both must be cleared simultaneously:

1. **DRAM wall (solve with verify-K):** K=1 Shannon floor is 4.716 GB/tok (3.929 dense + 0.479 routed MoE + 0.328 lm_head + 0.080 state/KV - 0.100 on-die pinning, `k1_60_r3_disassembly.md`), i.e. 18.42 ms/tok = 54.28 tok/s at the 256 GB/s wire and 47.71 tok/s at 225 GB/s sustained; live kernels achieve 28.67 tok/s. Amortizing dense + lm_head K-fold: K=2 -> 2.59 GB/tok (95 tok/s @ 256, 84 @ 225), K=4 -> 1.54 GB/tok (158 @ 256, 123 @ 200 realistic), K=8 -> 1.09 GB/tok (235 @ 256). **Verify-K >= 4 clears the DRAM wall at realistic achieved bandwidth.** This is also why the repo proves K=1 60 tok/s impossible and mandates breaking out of K=1.
2. **NVMe wall (NOT solved by verify-K on novel tokens):** sustained 100 tok/s needs byte hit >= 93.7% at the measured 5.2 GB/s thermal ceiling (>= 92.7% at an optimistic 6.0), vs 91.59% for Belady OPT at the current cache size and 83.72% live. Verify-K union sharing is only 1.03-1.16x on random routing; it only helps on correlated copy/edit spans (s~4-5), where the requirement drops to ~71-75% hit. **On novel tokens, sustained 100 tok/s is not reachable on this NVMe + 16 GiB cap today; the reachable sustained band is ~75-87 tok/s (Belady-class eviction) and ~39-49 tok/s live.**

Power envelope verdict: the overlapped phase-C shape (NPU DFlash2 draft during GPU NVMe waits, CPU < 1-2 threads, no SQPOLL, no busy-spin) holds the package at a modeled ~31-53 W, far under SPL 80 W, so STAPM never engages and GPU SCLK stays pinned. The observed 1.82-1.89x slowdown under CPU load 51-60 is the direct measurement of what happens when the CPU side eats the shared budget: at 100 tok/s that same contention would take a 10 ms/tok step to ~18-19 ms/tok. Protecting GPU SCLK means protecting the watt budget, and the watt budget means no CPU drafting, no spinning, no SQPOLL.

Recommended sustained configuration: verify-K 4-8 with NPU DFlash2 drafting overlapped into GPU NVMe-wait windows; Belady-class or better eviction with every possible GiB returned to the expert cache (NC16-v4/v5 dense fixes, `+645 MiB`); cross-layer gate depth 4; demand-first bandwidth-cancellable prefetch only; GDP+DSA checkpoints every turn boundary with RSS-charged slots; plan NVMe sustained at 5.0-5.2 GB/s with fold-dip p99 spikes; treat 100 tok/s as the cache-hot/correlated-span target and 75-87 tok/s as the honest sustained novel-token ceiling until cache capacity or drive thermal behavior changes.

## 5. Verification ledger (checks run this session)

| # | Check | Result |
|---|---|---|
| 1 | All four pinned primary sources read in full via `git show` (server.py 1,296 lines, telemetry.py 301, IOURING report 412, NPU blueprint 616) | done, direct read (subagents approval-blocked, extracted nothing) |
| 2 | Passive hardware reads: `lscpu`, hwmon 4/5/7/12, `/sys/block/nvme0n1/queue/*`, device model | done, values in section 0 |
| 3 | Frontier equation reproduces repo anchors (122.4 MiB/tok -> 49.7 tok/s @ 6.38; 166.15 -> 36.62; Belady 91.59% -> 66.1 MiB/tok) | reproduced exactly (sandbox computation) |
| 4 | User's 84/90/94% -> 12.8/7.8/4.7 GB/s arithmetic | confirmed within MiB~MB rounding; repo-exact 13.19/8.24/4.94 |
| 5 | Zero GPU/NPU opens: no `/dev/kfd`, `/dev/accel/accel0`, `/dev/dri` access this session; `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""` on every command | enforced |
| 6 | Zero `/sys` writes, zero `powercfg`, no builds, no repo tracked-file edits, no commits | enforced; only new file is this blueprint (untracked `results/arch_v7/`) |
| 7 | `nvme-cli` presence for PSD watts | absent; NVMe watts marked unverified |
| 8 | Stray processes at end | checked, see final report |

## 6. Not exercised

- No load was generated: every load-watt figure is `[model]`, not measured; per-rail power split (GPU CUs vs DRAM PHY vs NPU vs NVMe) unmeasured.
- SN5000S power-state descriptor watts: unverified (no `nvme-cli`; sysfs exposes temps only).
- No live io_uring submission, no QD sweep, no thermal soak run by this session; all NVMe behavior numbers are repo-measured anchors cited above, not re-measured here.
- Verify-K union sharing s(K) for K=4..16 on real traces: not measured in the sources read; random-routing model and the repo 128-token window point (s=4.92) are the only anchors. The io_uring sim explicitly did not exercise K>1 decode.
- Live `V5DualEmaRls` scorer not reimplemented anywhere; hit-rate rows quote repo-published values.
- Multi-batch/verify-K decode, prefill mode, draft rejection: not exercised by the sim or by this session.
- Server endpoints were read as code, not exercised over HTTP; no engine was run.
- NPU DFlash2 draft latency (~2-4 ms block-16) taken from dispatcher correction, not re-measured (NPU open forbidden).
- GPU SCLK-vs-watts curve: back-solved from one observed contention event (30.2 -> 55-57 ms at load 51-60), not a swept curve.
