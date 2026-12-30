#!/usr/bin/env python3
"""Generates per-token CrystalBall v3 cold-union guidance for a NCTRACE2 split.

For each token t, runs the trained `#1018` CrystalBall head on the causal
previous hidden row h_{t-1} (training target_offset=1) and writes the raw
unmasked P_need[28,512] quantized to uint8 (p*255). This is the exact
eviction-guidance signal consumed by UnifiedExpertCache::SetEvictionGuidance
in the live path; the trace replay uses it to measure the real guidance delta
instead of an oracle proxy.

Strictly CPU-only (HIP/ROCR hidden, 0 GPU/NPU opens), OMP=1, nice -n 10.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HIP_VISIBLE_DEVICES", "")
os.environ.setdefault("ROCR_VISIBLE_DEVICES", "")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.crystalball_head import CrystalBallHead
from scripts.train_crystalball import StreamingShardReader

N_MOE_LAYERS = 28
N_EXPERTS = 512


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-dir", type=Path, default=Path("/home/q/Development/Scratch/trace_v7_scaled"))
    ap.add_argument("--split", choices=("train", "val", "test"), default="test")
    ap.add_argument("--model", type=Path, default=Path("/home/q/Development/Projects/nemochonk-16g/models/crystalball_r256_int8.bin"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-tokens", type=int, default=0)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    head = CrystalBallHead.load(args.model)
    if not head.enabled:
        raise SystemExit(f"failed to load CrystalBall model {args.model}")

    shards = sorted(args.trace_dir.glob(f"shard_{args.split}_*.nctrace2"))
    if not shards:
        raise SystemExit(f"no {args.split} shards in {args.trace_dir}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    n_tokens = 0
    prev_h = None
    sum_p = 0.0
    n_p = 0
    max_p = 0.0
    with args.out.open("wb") as out_f:
        for sp in shards:
            r = StreamingShardReader(sp, verify_checksum=False)
            try:
                take = r.n_tokens
                if args.max_tokens > 0 and n_tokens + take > args.max_tokens:
                    take = args.max_tokens - n_tokens
                if take <= 0:
                    break
                win = 256
                for rs in range(0, take, win):
                    re = min(take, rs + win)
                    h_win = r.decode_h_rows(rs, re)
                    for i in range(h_win.shape[0]):
                        if prev_h is None:
                            pn = np.zeros((N_MOE_LAYERS, N_EXPERTS), dtype=np.float32)
                        else:
                            _, _, _, pn = head.score_cold_union(
                                prev_h,
                                resident_bitmap=None,
                                theta_w1=2.0,
                                return_p_need=True,
                            )
                        max_p = max(max_p, float(pn.max()))
                        sum_p += float(pn.sum())
                        n_p += int(pn.size)
                        q = np.clip(np.rint(pn * np.float32(255.0)), 0, 255).astype(np.uint8)
                        out_f.write(q.tobytes())
                        prev_h = h_win[i : i + 1]
                        n_tokens += 1
            finally:
                r.close()
            if args.max_tokens > 0 and n_tokens >= args.max_tokens:
                break

    elapsed = time.perf_counter() - t0
    payload = {
        "schema": "nc16.crystalball_guidance.v1",
        "trace_dir": str(args.trace_dir),
        "split": args.split,
        "model": str(args.model),
        "n_tokens": n_tokens,
        "bytes": int(args.out.stat().st_size),
        "elapsed_sec": elapsed,
        "p_need_mean": sum_p / max(1, n_p),
        "p_need_max": max_p,
        "quantization": "uint8 p*255",
    }
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[crystalball_guidance] tokens={n_tokens} bytes={payload['bytes']} "
          f"elapsed={elapsed:.2f}s mean_p={payload['p_need_mean']:.4f} max={max_p:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
