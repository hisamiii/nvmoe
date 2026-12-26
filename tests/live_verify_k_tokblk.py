#!/usr/bin/env python3
"""Live check that the verify-GEMV token block (NC16_VK_TOKBLK) is numerically
identical to the K=1 GEMV path on real weights.

The runtime dispatch (`runtime/nc16_decode_step.cc`, NC16_CODEC_BF16_TANS_W64)
picks the 4/8/16-token verify kernel from the token count. This harness drives
both live paths on the same 16 tokens from the same deterministic state:

  --mode ref    16 x forward_token(K=1 gemv), argmax per position
  --mode verify decode_step.verify_k(16 tokens) -> argmax per position

`ref` never touches the verify kernels, so it is the ground truth for the
`verify` run under either NC16_VK_TOKBLK setting.

  tests/live_verify_k_tokblk.py --mode ref
  NC16_VK_TOKBLK=8  tests/live_verify_k_tokblk.py --mode verify
  NC16_VK_TOKBLK=16 tests/live_verify_k_tokblk.py --mode verify
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.config import DEFAULT_HSACO_DIR, DEFAULT_NC16_PATH  # noqa: E402
from engine.model_engine import NemoChonkEngine, SamplingParams  # noqa: E402

PROMPT = [1, 2, 3, 4, 5]


def build_engine() -> NemoChonkEngine:
    return NemoChonkEngine(
        nc16_path=str(DEFAULT_NC16_PATH),
        backend="loom_gpu",
        hsaco_dir=str(DEFAULT_HSACO_DIR),
        enable_suffix_spec=True,
        suffix_max_draft_len=15,
    )


def warm_state(eng: NemoChonkEngine) -> int:
    eng.reset_state()
    last = None
    for tok, _stats in eng.generate_stream(
        PROMPT, SamplingParams(max_tokens=2, temperature=0.0), use_prefix_cache=False
    ):
        last = int(tok)
    pos = int(eng.seq_len)
    return last, pos


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ref", "verify"], required=True)
    args = ap.parse_args()

    eng = build_engine()
    last, pos = warm_state(eng)
    batch = [last] + [last] * 15

    if args.mode == "ref":
        ids = []
        for i, tok in enumerate(batch):
            lg = eng.forward_token(int(tok), pos + i, abliterate=False, compute_logits=True)
            if lg is None:
                print("forward_token returned None")
                return 1
            ids.append(int(np.argmax(lg)))
        out = {"mode": "ref", "pos": pos, "batch0": batch[0], "ids": ids}
    else:
        k, ids_k, _lgs, _uf = eng.decode_step.verify_k(
            batch, pos, abliterate=False, match_len=0
        )
        out = {
            "mode": "verify",
            "pos": pos,
            "batch0": batch[0],
            "k_exec": int(k),
            "ids": [int(x) for x in ids_k[: int(k)]],
        }

    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith(("VmHWM:", "VmSwap:")):
                    out[line.split(":")[0]] = line.split(":", 1)[1].strip()
    except OSError:
        pass
    eng.close()
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
