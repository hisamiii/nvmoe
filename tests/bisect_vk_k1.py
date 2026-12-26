#!/usr/bin/env python3
"""bisect_vk_k1.py: per-block residual diff of K=1 step_token path vs batched
verify_k(K=1, NC16_VERIFY_SEQ=0) on the live v6 archive.

reference (K=1 path): debug_load_embed(cur_tok) then run_block(blk, pos0) for
every block, dumping ws slices after each block (ref_b<blk>_*); ends with
debug_final_readout (ref_final_*, ref token id).

batched (verify path): verify_k([cur_tok], pos0) with NC16_VERIFY_SEQ=0 and
NC16_VK_BISECT=<dir>; the C++ bisect branch runs fully synchronous per block
and dumps vk slices (batch_b<blk>_*, batch_stepA_b<blk>_*, batch_final_*).

both runs start from an identical re-prefilled state; the script runs
ref/batch twice (ref1,batch1,ref2,batch2) to check state determinism.

usage:
  rm -rf /tmp/vkbisect && mkdir -p /tmp/vkbisect
  timeout 900 env NC16_HAL_SPIN_US=0 NC16_VERIFY_SEQ=0 NC16_VK_BISECT=/tmp/vkbisect \
      /home/q/Development/Scratch/venv/bin/python3 tests/bisect_vk_k1.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

WT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WT))

from engine.config import DEFAULT_HSACO_DIR, DEFAULT_TEKKEN_PATH  # noqa: E402
from engine.model_engine import NemoChonkEngine  # noqa: E402
from engine.runtime_bridge import (  # noqa: E402
    NC16_DECODE_GREEDY_CS,
    NC16_DECODE_NO_LOGITS,
)
from engine.tokenizer import TekkenTokenizer  # noqa: E402

V6_PATH = "/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v6.nc16"
DUMP_DIR = Path(os.environ.get("NC16_VK_BISECT", "/tmp/vkbisect"))

SLICES = ["streams", "x_norm", "routed_in", "router_logits", "h_lat", "top_w",
          "upd", "mlp_a", "shared_out", "routed_out", "gdp_y", "dsa_o"]


def make_prompt() -> list[int]:
    tok = TekkenTokenizer(DEFAULT_TEKKEN_PATH)
    enc_fn = (getattr(tok, "encode_text", None) or getattr(tok, "encode_ordinary", None)
              or (lambda s: tok._tok.encode(s)))
    bos = getattr(tok, "bos_id", 1)
    return [bos] + list(enc_fn("The capital of France is"))


def build_engine() -> NemoChonkEngine:
    return NemoChonkEngine(
        nc16_path=V6_PATH,
        hsaco_dir=str(DEFAULT_HSACO_DIR),
        backend="loom_gpu",
        expert_cache_gib=11.0,
        enable_penumbra_lm_head=True,
        enable_suffix_spec=True,
        suffix_max_draft_len=15,
        enable_warm_prefill=True,
        use_v5_rls_cache=True,
        enable_k1_megakernels=True,
        enable_spec_prefetch=True,
        enable_multiclass_slabs=True,
        max_rss_gib=16.0,
    )


def prefill(eng, prompt):
    eng.reset_state()
    for pos, tid in enumerate(prompt[:-1]):
        eng.decode_step.step_token(token_id=int(tid), token_pos=pos, abliterate=0,
                                   mode=NC16_DECODE_NO_LOGITS, cs_margin=0.0)
    return int(prompt[-1]), len(prompt) - 1


def run_reference(eng, cur_tok, pos0, tag_prefix):
    """K=1 path block-by-block. returns (ref_tok, n_blocks)."""
    ds = eng.decode_step
    ds.debug_load_embed(cur_tok)
    ds.debug_dump_ws(f"{tag_prefix}_embed")
    n_blocks = 0
    for blk in range(0, 128):
        try:
            ds.run_block(blk, pos0)
        except RuntimeError as e:
            if "out of range" in str(e):
                break
            raise
        ds.debug_dump_ws(f"{tag_prefix}_b{blk}")
        n_blocks += 1
    ref_tok = ds.debug_final_readout(NC16_DECODE_GREEDY_CS, 0.0)
    return ref_tok, n_blocks


def run_batched(eng, cur_tok, pos0):
    """batched verify_k K=1 (NC16_VERIFY_SEQ=0); C++ dumps batch_* slices."""
    ke, ids, lgs, uf = eng.decode_step.verify_k(
        [cur_tok], pos0, abliterate=False, mode=NC16_DECODE_GREEDY_CS,
        cs_margin=0.0, match_len=0)
    return int(ke), int(ids[0])


def snapshot_batch_dumps(pass_i):
    """rename batch_* -> batch<pass_i>_* so the next pass does not overwrite."""
    import shutil
    for p in sorted(DUMP_DIR.glob("batch_*.bin")):
        shutil.move(str(p), str(DUMP_DIR / p.name.replace("batch_", f"batch{pass_i}_", 1)))


def load_slice(tag, slice_name):
    p = DUMP_DIR / f"{tag}_{slice_name}.bin"
    if not p.is_file():
        return None
    return np.fromfile(p, dtype=np.float32)


def cmp_arr(a, b):
    if a is None or b is None:
        return None
    n = min(len(a), len(b))
    if n == 0:
        return None
    a, b = a[:n].astype(np.float64), b[:n].astype(np.float64)
    d = np.abs(a - b)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    corr = float(np.dot(a, b) / denom) if denom > 0 else 1.0
    return {
        "n": int(n),
        "max_abs": float(d.max()),
        "mean_abs": float(d.mean()),
        "n_diff": int((d > 0).sum()),
        "n_diff_1e4": int((d > 1e-4).sum()),
        "corr": corr,
    }


def main():
    prompt = make_prompt()
    print(f"prompt={prompt} dump_dir={DUMP_DIR}", flush=True)
    eng = build_engine()
    try:
        results = {}
        # pass 1: ref1 -> batch1 ; pass 2: ref2 -> batch2 (determinism check)
        for pass_i in (1, 2):
            cur_tok, pos0 = prefill(eng, prompt)
            t0 = time.time()
            ref_tok, n_blocks = run_reference(eng, cur_tok, pos0, f"ref{pass_i}")
            t_ref = time.time() - t0
            print(f"pass{pass_i} reference: n_blocks={n_blocks} ref_tok={ref_tok} ({t_ref:.1f}s)", flush=True)

            cur_tok, pos0 = prefill(eng, prompt)
            t0 = time.time()
            ke, batch_tok = run_batched(eng, cur_tok, pos0)
            t_batch = time.time() - t0
            snapshot_batch_dumps(pass_i)
            print(f"pass{pass_i} batched: ke={ke} batch_tok={batch_tok} ({t_batch:.1f}s)", flush=True)
            results[f"pass{pass_i}"] = {"ref_tok": ref_tok, "batch_tok": batch_tok,
                                        "n_blocks": n_blocks, "ke": ke}

        # determinism: ref1 vs ref2, batch1 vs batch2
        print("=== determinism (ref1 vs ref2 streams) ===", flush=True)
        n_det_bad = 0
        for blk in range(results["pass1"]["n_blocks"]):
            c = cmp_arr(load_slice(f"ref1_b{blk}", "streams"), load_slice(f"ref2_b{blk}", "streams"))
            if c and (c["max_abs"] > 0 or c["n_diff"] > 0):
                n_det_bad += 1
                print(f"  ref b{blk} streams DIFF: {json.dumps(c)}", flush=True)
        print(f"  ref determinism bad blocks: {n_det_bad}", flush=True)
        print("=== determinism (batch1 vs batch2 streams) ===", flush=True)
        n_det_bad = 0
        for blk in range(results["pass1"]["n_blocks"]):
            c = cmp_arr(load_slice(f"batch1_b{blk}", "streams"), load_slice(f"batch2_b{blk}", "streams"))
            if c and (c["max_abs"] > 0 or c["n_diff"] > 0):
                n_det_bad += 1
                print(f"  batch b{blk} streams DIFF: {json.dumps(c)}", flush=True)
        print(f"  batch determinism bad blocks: {n_det_bad}", flush=True)
        # per-block diff ref2 (K=1 path) vs batch2 (verify path)
        print("=== per-block diff: ref2 (K=1 path) vs batch2 (verify path) ===", flush=True)
        n_blocks = results["pass2"]["n_blocks"]
        first_bad = None
        for blk in range(n_blocks):
            row = {"blk": blk}
            for s in SLICES:
                a = load_slice(f"ref2_b{blk}", s)
                b = load_slice(f"batch2_b{blk}", s)
                c = cmp_arr(a, b)
                if c:
                    row[s] = c
            st = row.get("streams")
            bad = st and (st["max_abs"] > 1e-4)
            if bad and first_bad is None:
                first_bad = blk
            if bad or blk < 3 or blk >= n_blocks - 2:
                print(f"b{blk}: " + json.dumps({k: (round(v['max_abs'], 8), round(v['corr'], 6), v['n_diff_1e4']) for k, v in row.items() if k != 'blk'}), flush=True)
        print(f"first diverging block (streams max_abs>1e-4): {first_bad}", flush=True)

        # stepA slices for moe blocks: ref2_b<blk> (post run_block incl body) vs batch2_stepA_b<blk>
        print("=== stepA diff (router inputs) per moe block ===", flush=True)
        for blk in range(n_blocks):
            for s in ("routed_in", "router_logits", "h_lat"):
                a = load_slice(f"ref2_b{blk}", s)
                b = load_slice(f"batch2_stepA_b{blk}", s)
                if b is None:
                    continue
                c = cmp_arr(a, b)
                if c and c["max_abs"] > 1e-4:
                    print(f"  stepA b{blk} {s} DIFF: {json.dumps(c)}", flush=True)

        # final (debug_final_readout dumps tag ref_final; last pass wins = pass2)
        print("=== final readout diff ===", flush=True)
        for s in ("x_norm", "streams"):
            c = cmp_arr(load_slice("ref_final", s), load_slice("batch2_final", s))
            print(f"  final {s}: {json.dumps(c)}", flush=True)
        print("RESULT " + json.dumps(results), flush=True)
        print(f"ref_tok==batch_tok: {results['pass2']['ref_tok'] == results['pass2']['batch_tok']}", flush=True)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
