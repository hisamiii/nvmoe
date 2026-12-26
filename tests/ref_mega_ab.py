#!/usr/bin/env python3
"""ref_mega_ab.py: K=1 reference dumps with megakernels ON vs OFF, same prefill.

run twice with different env:
  NC16_MEGA=1 TAG=mega  -> enable_k1_megakernels=True
  NC16_MEGA=0 TAG=nomega -> enable_k1_megakernels=False
then compare mega_b* vs nomega_b* dumps.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

WT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WT))

from engine.config import DEFAULT_HSACO_DIR, DEFAULT_TEKKEN_PATH  # noqa: E402
from engine.model_engine import NemoChonkEngine  # noqa: E402
from engine.runtime_bridge import NC16_DECODE_GREEDY_CS, NC16_DECODE_NO_LOGITS  # noqa: E402
from engine.tokenizer import TekkenTokenizer  # noqa: E402

V6_PATH = "/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v6.nc16"
DUMP_DIR = Path(os.environ.get("NC16_VK_BISECT", "/tmp/vkbisect"))
TAG = os.environ.get("TAG", "mega")
MEGA = os.environ.get("NC16_MEGA", "1") == "1"


def make_prompt() -> list[int]:
    tok = TekkenTokenizer(DEFAULT_TEKKEN_PATH)
    enc_fn = (getattr(tok, "encode_text", None) or getattr(tok, "encode_ordinary", None)
              or (lambda s: tok._tok.encode(s)))
    bos = getattr(tok, "bos_id", 1)
    return [bos] + list(enc_fn("The capital of France is"))


def main():
    prompt = make_prompt()
    eng = NemoChonkEngine(
        nc16_path=V6_PATH, hsaco_dir=str(DEFAULT_HSACO_DIR), backend="loom_gpu",
        expert_cache_gib=11.0, enable_penumbra_lm_head=True, enable_suffix_spec=True,
        suffix_max_draft_len=15, enable_warm_prefill=True, use_v5_rls_cache=True,
        enable_k1_megakernels=MEGA, enable_spec_prefetch=True,
        enable_multiclass_slabs=True, max_rss_gib=16.0,
    )
    try:
        eng.reset_state()
        for pos, tid in enumerate(prompt[:-1]):
            eng.decode_step.step_token(token_id=int(tid), token_pos=pos, abliterate=0,
                                       mode=NC16_DECODE_NO_LOGITS, cs_margin=0.0)
        cur_tok, pos0 = int(prompt[-1]), len(prompt) - 1
        ds = eng.decode_step
        ds.debug_load_embed(cur_tok)
        ds.debug_dump_ws(f"{TAG}_embed")
        n = 0
        for blk in range(0, 128):
            try:
                ds.run_block(blk, pos0)
            except RuntimeError as e:
                if "out of range" in str(e):
                    break
                raise
            ds.debug_dump_ws(f"{TAG}_b{blk}")
            n += 1
        tok = ds.debug_final_readout(NC16_DECODE_GREEDY_CS, 0.0)
        print(f"TAG={TAG} MEGA={MEGA} n_blocks={n} ref_tok={tok}", flush=True)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
