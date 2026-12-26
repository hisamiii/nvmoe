#!/usr/bin/env python3
"""golden parity + 0-flop tap capture smoke test on the live v5 engine.

runs the standard 12-token golden prompt [1,2,3,4,5] greedy K=1 decode and
checks the token sequence against the recorded golden. with --taps, enables
NC16_TAP_CAPTURE and additionally dumps per-token taps (x_norm at sublayers
[5,21,39,57] + final readout 72, 28L router expert IDs, token ids) to .npz.

usage:
  python tests/tap_capture_smoke.py [--taps] [--out FILE.npz] [--n 12]
"""
import argparse
import os
import sys
import time

sys.path.insert(0, ".")
from pathlib import Path

import numpy as np

from engine.config import DEFAULT_NC16_PATH, DEFAULT_HSACO_DIR
from engine.model_engine import NemoChonkEngine, SamplingParams

GOLDEN = [13125, 1046, 3339, 1460, 1327, 24996, 11205, 1320, 10188, 1413, 2906, 1398]
PROMPT = [1, 2, 3, 4, 5]


def rss_swap():
    rss = hwm = swap = None
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                rss = line.split()[1]
            elif line.startswith("VmHWM:"):
                hwm = line.split()[1]
            elif line.startswith("VmSwap:"):
                swap = line.split()[1]
    return rss, hwm, swap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--taps", action="store_true", help="enable tap capture")
    ap.add_argument("--out", default="", help="npz output path for taps")
    ap.add_argument("--n", type=int, default=12, help="tokens to generate")
    ap.add_argument("--model", default=str(DEFAULT_NC16_PATH))
    args = ap.parse_args()

    if args.taps:
        os.environ["NC16_TAP_CAPTURE"] = "1"

    print(f"=== tap capture smoke (taps={args.taps}, n={args.n}) ===", flush=True)
    t0 = time.time()
    eng = NemoChonkEngine(
        nc16_path=args.model,
        backend="loom_gpu",
        expert_cache_gib=6.0,
        hsaco_dir=str(DEFAULT_HSACO_DIR),
        tap_capture=args.taps,
    )
    print(f"engine created in {time.time()-t0:.1f}s", flush=True)
    rss, hwm, swap = rss_swap()
    print(f"post-load: VmRSS={rss} kB VmHWM={hwm} kB VmSwap={swap} kB", flush=True)

    # warmup (not measured, not captured)
    params = SamplingParams(max_tokens=8, temperature=0.0)
    for tok, stats in eng.generate_stream(PROMPT, params):
        pass
    eng.reset_state()

    # measured golden run, teacher-forced via generate_stream (greedy)
    tokens = []
    taps_x, taps_r, taps_m = [], [], []
    params = SamplingParams(max_tokens=args.n, temperature=0.0)
    t0 = time.time()
    for i, (tok, stats) in enumerate(
        eng.generate_stream(PROMPT, params, use_prefix_cache=False)
    ):
        tokens.append(int(tok))
        if args.taps:
            x, r, m = eng.decode_step.read_taps()
            taps_x.append(x.copy())
            taps_r.append(r.copy())
            taps_m.append(m.copy())
        print(f"  tok {i}: {tok}", flush=True)
    total_ms = (time.time() - t0) * 1000

    ok = tokens[: len(GOLDEN)] == GOLDEN[: len(tokens)]
    print(f"golden parity: {'PASS' if ok else 'FAIL'}", flush=True)
    print(f"tokens: {tokens}", flush=True)
    if not ok:
        print(f"expected: {GOLDEN[:len(tokens)]}", flush=True)
    print(f"total: {total_ms:.0f} ms for {len(tokens)} tok "
          f"({total_ms/max(1,len(tokens)):.1f} ms/tok)", flush=True)

    if args.taps and args.out:
        np.savez_compressed(
            args.out,
            tokens=np.array(tokens, dtype=np.int32),
            prompt=np.array(PROMPT, dtype=np.int32),
            xnorm=np.stack(taps_x) if taps_x else np.zeros((0, 5, 3072), np.float32),
            router=np.stack(taps_r) if taps_r else np.zeros((0, 28, 16), np.int32),
            meta=np.stack(taps_m) if taps_m else np.zeros((0, 8), np.int32),
        )
        print(f"taps saved to {args.out}", flush=True)
        if taps_m:
            m0 = taps_m[0]
            print(f"meta[0]: token_id={m0[0]} pos={m0[1]} valid={m0[2]} "
                  f"topk={m0[3]} path={m0[4]}", flush=True)
            x0 = taps_x[0]
            print(f"xnorm[0] slot norms: "
                  f"{[float(np.linalg.norm(x0[s])) for s in range(5)]}", flush=True)
            r0 = taps_r[0]
            print(f"router[0] moe0 top10: {r0[0,:10].tolist()}", flush=True)
            print(f"router[0] moe7 top10: {r0[7,:10].tolist()}", flush=True)

    rss, hwm, swap = rss_swap()
    print(f"peak: VmRSS={rss} kB VmHWM={hwm} kB VmSwap={swap} kB", flush=True)
    eng.close()
    print("done", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
