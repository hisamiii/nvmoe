#!/usr/bin/env python3
"""Attribute one live 16-token `verify_k` call: wall vs submit/wait count.

verify_k is a host-driven loop (one submit and one blocking wait per MoE
layer), so wall time is not GPU span. This prints the per-call deltas of
gpu_submits / gpu_waits / gpu_wait_us next to wall time, which is what tells
a submission-bound loop from a GPU-bound one. Pair with NC16_HAL_IO_TIMING=1
for the host-side submit and wait split.

  /home/q/Downloads/bin/python3 tests/probe_vk_submits.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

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
    for tok, _st in eng.generate_stream(
        PROMPT, SamplingParams(max_tokens=2, temperature=0.0), use_prefix_cache=False
    ):
        last = int(tok)
    pos = int(eng.seq_len)
    batch = [last] + [last] * 15

    eng.decode_step.verify_k(batch, pos, abliterate=False, match_len=0)

    rows = []
    for _ in range(int(os.environ.get("REPS", "5"))):
        before = eng.decode_step.perf_stats()
        t0 = time.perf_counter()
        k, ids, _l, _u = eng.decode_step.verify_k(
            batch, pos, abliterate=False, match_len=0
        )
        wall = (time.perf_counter() - t0) * 1e3
        after = eng.decode_step.perf_stats()
        rows.append(
            {
                "wall_ms": round(wall, 3),
                "d_submits": after.get("gpu_submits", 0) - before.get("gpu_submits", 0),
                "d_waits": after.get("gpu_waits", 0) - before.get("gpu_waits", 0),
                "d_gpu_wait_ms": round(
                    after.get("gpu_wait_us", 0) - before.get("gpu_wait_us", 0), 1
                )
                / 1000.0,
                "d_tokens": after.get("tokens_stepped", 0)
                - before.get("tokens_stepped", 0),
                "ids0": [int(x) for x in ids[:4]],
            }
        )
    eng.close()
    print(json.dumps({"rows": rows}, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
