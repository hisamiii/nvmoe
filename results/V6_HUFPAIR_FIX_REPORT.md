# v6 `huf_pair` fix - the w1 desc clobber, and the test bug that hid it

branch `feat/v6-hufpair-fix`, base `5fcf36e`, gfx1151 40 CU, 30.52 GiB, 0 swap,
`DPM=auto`, `NC16_HAL_SPIN_US=0`, no `/dev/accel/accel0`, no `#962` salvage.

## headline

- the last v6 MoE bug is a **host-staging clobber of the single `v6_huf_desc` bank**,
  not a kernel/ABI/bit-order bug. fixed with a second desc bank.
- v6 MoE parity is now **27/27 PASS** (`<= 2e-4`, w1 rel `8.5e-07..1.1e-06`,
  combined w2 rel `1.1e-06`) and the v6 file parity suite is **226/226 PASS**.
- the old w2 failure was a **test-side reference bug** (a strided numpy view),
  so the "w2 broken" signal in the handoff was measuring the test, not the kernel.
- live 72L `v6.nc16` went from `[1032] x12` to **10/12 golden tokens**, p50
  **58.417 ms**, but **12/12 is NOT reached**: tokens 10..11 still diverge and the
  bench's pass1/pass2 equality assertion can fail (timing dependent).

## 1. root cause: one `v6_huf_desc` bank shared by w1 and w2

`DispatchMoeV6HufPairW1` and `DispatchMoeV6HufPairW2` both staged their 8 x i32
`exp_desc` rows (`n_alive`, `cl_base`, `g64_base`, `st_i`, `scb_base`, `base_e8m0`)
into the same `ws.v6_huf_desc` bank, indexed by global expert id. the host stages
the **whole token command buffer** before submit, so the w2 staging of layer L
overwrote the w1 desc rows of layer L (same eids) before the w1 kernel ran.

proof (one-shot): with the w2 `dp[]` writes disabled, `L0E0 w1 h_act` error dropped
from `5.532e+00` (rel `9.886e-01`) to `4.768e-06` (rel `8.522e-07`) and w2 failed
instead.

fix: `nc16_buf_slice_t v6_huf_desc_w2;` (a second bank) in
`runtime/nc16_decode_step.h`, mirrored in `engine/runtime_bridge.py` and sized in
`engine/model_engine.py` (`n_experts * 8 * 4`); the w2 dispatches (zskip + rm,
w1/w2 e8m0 probe ctx) now read/write that bank. `sizeof(nc16_ws_layout_t)`
1184 -> 1200, `v6_huf_desc_w2` at offset 1184.

## 2. the w2 "failure" was a test reference bug

`nc16_strip_and_canon_expert` writes **compacted** payloads into the front of each
buffer (dead rows/columns stripped). for `w1n` `(4096, 768)` the slice `[:na]` is
that prefix, so w1 checked out. for `w2n` `(768, 4096)` the reference used
`w2n[:, :na]`, a **strided view of the first `na` original columns** (dead columns
included), which is 2.46 M of 2.70 M nibbles different from the compacted payload.

- `tests/test_v6_gpu_moe.py`: `w2n.ravel()[:768*na].reshape(768, na)` -> the whole
  probe now passes: `27 passed, 0 failed`, `combined w2 out err=4.470e-07
  rel=1.085e-06`.
- the archive stream itself was always exact: decode of the on-disk w2 zskip
  stream == the packer's compacted nibbles, `0` diffs, and the production
  `routed_sum` == the corrected cpu reference to `6.6e-07`.
- same reference bug fixed in `tests/test_shannon_fast_codec.py` and
  `tests/test_shannon_fast_gpu.py`; `shootout_real_weights` also bound
  `sfc_mx4_huf_pair_count` with **9** of its **10** ctypes params (the `pair_mode`
  slot added in `4a2a6fd`), so `counts_out` landed in the garbage register - that
  was the "segfault in this env". both fixed, cpu suite now reports
  `[ALL CPU PASS] elapsed=20.22s`.
- `tests/test_v6_file_parity.py`: `sizeof(Nc16WsLayout)` 1184 -> 1200 and
  `v6_huf_desc_w2: 1184` added to the offset table.

## 3. live 72L runs

| run | tokens | p50 ms | submits/waits | ssd misses | penumbra | slots | peak GiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v6 `--no-k1` | 10/12 golden | 58.417 | 58.5 / 29.0 | 19 | 12 / 0 | 3587 | 15.85 |
| v6 default (K1) | 10/12 golden (pass1), pass2 differs | n/a | n/a | n/a | n/a | n/a | n/a |
| v5 x2 | **12/12 exact** both | 36.042 / 36.103 | 1.0 / 1.0 | 0 | 12 / 0 | 3590 | 15.91 / 15.90 |

v6 golden match is the prefix `[13125, 1046, 3339, 1460, 1327, 24996, 11205, 1320,
10188, 1413]`; the run then emits `1327, 9056` instead of `2906, 1398`.
prompt is `[1, 2599, 9056, 1398, 10188, 1460]`, so both variants emit prompt tokens
at the tail.

v5 cpp per token: `gpu_wait 35.0 ms`, `cpu_route 1.0 ms`, `lmh 0.001 ms`.
v6 cpp per token: `gpu_wait 50.2 ms`, `cpu_route 1.8 ms`, `uring_wait 2.1 ms`,
`lmh 5.8 ms`, `zero_copy_slab_reads 19`.

## 4. remaining defect (not fixed)

`pass1` is the same 12 tokens across three flag combinations
(`default`, `--no-k1`, `--no-k1 --no-spec-prefetch`), but `pass2` (reset + prefill +
decode, 0 ssd misses) flips between that list and
`[13125, 1046, 13125, 1460, 1327, 9056, 1398, 10188, 1046, 13125, 1460, 1327]`
depending on prefetch timing. that is host/GPU ordering, not MoE arithmetic (the
MoE is exact against cpu in section 2), and it is v6 only (v5 is 1 CB/token).

most likely place: the per-layer v6 host staging of the pipelined moe body. every
layer the host (a) `std::memset`s `ws.h_act` zeroing the same slot addresses the
still-in-flight previous layer's `sfc_mx4_huf_pair_w2_zskip` reads, and (b) rewrites
the per-eid desc rows that the in-flight w1/w2 dispatches read. only
`gpu_waits=29` per token for 72 layers, so most layers do not wait before those
host writes.

candidate fixes, in increasing cost: rotate the `h_act`/desc offsets per layer so
host writes never touch an address an in-flight dispatch reads; or make
`sfc_mx4_huf_pair_w1` write all 4096 rows (including the dead ones as 0) and drop
the host memset; or `batch_submit_and_wait` before the moe body host staging
(costs chaining, which is already `58.5` submits/token, i.e. v6 still does not
chain into 1 CB).

## 5. verification run list

- `tests/test_v6_gpu_dense.py --n-dwz 32` -> **76 passed, 0 failed**, all `<= 2e-4`.
- `tests/test_v6_gpu_moe.py --n-experts 3` -> **27 passed, 0 failed**.
- `tests/test_v6_file_parity.py` -> **226 passed, 0 failed**.
- `tests/test_shannon_fast_codec.py` -> **ALL CPU PASS**, 20.22 s.
- `scripts/compile_deploy.sh` -> `=== deploy result: ALL_PASS ===`, 18/18 kernels,
  `hazards=0`, `spills=0`.
- live v5 x2 and v6 x3 as in section 3, each under `timeout 280`, 0 stray procs
  after, `/dev/kfd` free.
- `cmake --build runtime/build` had to be re-run for
  `libnc16_warm_prefill.so`: the checked-in build dir carried a stale object that
  left `nc16::HoptDistanceLut::HoptDistanceLut(double,unsigned,unsigned)`
  undefined and aborted every engine run with `OSError: undefined symbol`.
  reconfiguring + rebuilding the target fixed it.

no `.loom` kernel was edited this session, so the full-grid sanitizer gate was not
needed for a kernel change; the deployed hsacos are the ones
`scripts/compile_deploy.sh` rebuilt (`results/loom_compile_deploy.log`).
