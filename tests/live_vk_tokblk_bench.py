#!/usr/bin/env python3
"""Time the live 16-token verify_k path (real runtime dispatch) N times.

This is the honest A/B for the verify token block: it drives the same
`decode_step.verify_k` entry the suffix-spec loop uses, so the dispatch in
`runtime/nc16_decode_step.cc` (NC16_VK_TOKBLK) is exercised for real. Pair it
with NC16_HAL_PROFILE=1 to see which kernels the time actually goes to.

  NC16_VK_TOKBLK=8  /home/q/Downloads/bin/python3 tests/live_vk_tokblk_bench.py
  NC16_VK_TOKBLK=16 /home/q/Downloads/bin/python3 tests/live_vk_tokblk_bench.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from engine.config import DEFAULT_HSACO_DIR, DEFAULT_NC16_PATH  # noqa: E402
from engine.model_engine import NemoChonkEngine, SamplingParams  # noqa: E402

PROMPT = [1, 2, 3, 4, 5]


def main() -> int:
    eng = NemoChonkEngine(
        nc16_path=str(DEFAULT_NC16_PATH),
        backend="loom_gpu",
        hsaco_dir=str(DEFAULT_HSACO_DIR),
        enable_suffix_spec=True,
        suffix_max_draft_len=15,
    )
    eng.reset_state()
    last = None
    for tok, _st in eng.generate_stream(PROMPT, SamplingParams(max_tokens=2, temperature=0.0),
                                        use_prefix_cache=False):
        last = int(tok)
    pos = int(eng.seq_len)
    batch = [last] + [last] * 15

    # warmup: this is the only call that sees a virgin state, so its ids are the
    # comparable ones (`verify_k` without `verify_commit` keeps re-writing the
    # 16 verify slots, so later calls read a drifted state).
    k, ids0, _l, _u = eng.decode_step.verify_k(batch, pos, abliterate=False, match_len=0)
    assert int(k) == 16, k

    times = []
    for _ in range(int(os.environ.get("REPS", "10"))):
        t0 = time.perf_counter()
        k, ids, _l, _u = eng.decode_step.verify_k(batch, pos, abliterate=False, match_len=0)
        times.append((time.perf_counter() - t0) * 1e3)

    per_stats = eng.decode_step.perf_stats()
    out = {
        "tokblk": os.environ.get("NC16_VK_TOKBLK", "(default)"),
        "ms": [round(t, 3) for t in times],
        "ms_min": round(min(times), 3),
        "ms_p50": round(sorted(times)[len(times) // 2], 3),
        "ms_mean": round(sum(times) / len(times), 3),
        "ms_tok_min": round(min(times) / 16, 3),
        "gpu_submits_per_tok": round(per_stats.get("gpu_submits", 0) / max(1, per_stats.get("tokens_stepped", 1)), 3),
        "ids_first_call": [int(x) for x in ids0[:16]],
        "ids_last_call": [int(x) for x in ids[:16]],
    }
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith(("VmHWM:", "VmSwap:")):
                    out[line.split(":")[0]] = line.split(":", 1)[1].strip()
    except OSError:
        pass
    eng.close()
    print(json.dumps(out), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
