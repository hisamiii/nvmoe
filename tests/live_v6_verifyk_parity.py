#!/usr/bin/env python3
"""Live v6.nc16 verify-K parity harness (K=1,2,4,8,16) on /dev/kfd.

Mirrors the tests/bench_k1_v5_72l.py e2e_gpu protocol (BOS + "The capital of
France is" prompt, step_token-driven, mode=1 GREEDY_CS, cs_margin=0.0) so the
K=1 reference continuation IS the golden sequence, then proves on the live v6
archive (#1045 pass-2 deliverable):

  --mode parity     per-K rows: decode_step.verify_k(batch, pos0) per-position
                    greedy ids must equal the K=1 step_token reference on the
                    same prefilled state; full-accept rows (draft = true
                    continuation) commit via verify_commit(K, pos0) and the
                    next step_token must continue the reference exactly;
                    partial-accept rows (draft deliberately wrong after AL
                    accepted drafts) commit via verify_commit(AL+1, pos0) and
                    the continuation must still match (rollback exactness).
                    logs ms/step (verify_k wall), verify_commit wall, tok/s at
                    full accept and at AL=4/6, peak RSS, swap.

  --mode e2e_k1     generate_stream control run (use_suffix_spec=False) on the
                    same prompt: emitted 12 tokens vs the K=1 golden.

  --mode e2e_spec   generate_stream with the suffix-spec verify-K loop enabled
                    (use_suffix_spec=True) on a repetitive prompt (phrase
                    twice) so the OmniSuffix drafter proposes drafts: emitted
                    12 tokens must equal the pure K=1 control run on the same
                    prompt exactly (production-loop bit-exactness, incl.
                    verify_commit rollback when NC16_VERIFY_SEQ_EARLY=0).

golden (b33e25d, results/V6_NEON_24MS_REPORT.md section 4):
  [13125, 1046, 3339, 1460, 1327, 24996, 11205, 1320, 10188, 1413, 2906, 1398]

usage:
  timeout 600 env NC16_HAL_SPIN_US=0 python3 tests/live_v6_verifyk_parity.py --mode parity
  timeout 600 env NC16_HAL_SPIN_US=0 python3 tests/live_v6_verifyk_parity.py --mode e2e_k1
  timeout 600 env NC16_HAL_SPIN_US=0 python3 tests/live_v6_verifyk_parity.py --mode e2e_spec
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.config import DEFAULT_HSACO_DIR, DEFAULT_TEKKEN_PATH  # noqa: E402
from engine.model_engine import NemoChonkEngine, SamplingParams  # noqa: E402
from engine.runtime_bridge import (  # noqa: E402
    NC16_DECODE_GREEDY_CS,
    NC16_DECODE_NO_LOGITS,
)
from engine.tokenizer import TekkenTokenizer  # noqa: E402

V6_PATH = "/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v6.nc16"
# K=1 12-token golden at b33e25d for the bench_k1_v5_72l.py e2e_gpu protocol.
GOLDEN12 = [13125, 1046, 3339, 1460, 1327, 24996, 11205, 1320, 10188, 1413, 2906, 1398]


def make_prompt() -> list[int]:
    tok = TekkenTokenizer(DEFAULT_TEKKEN_PATH)
    enc_fn = (
        getattr(tok, "encode_text", None)
        or getattr(tok, "encode_ordinary", None)
        or (lambda s: tok._tok.encode(s))
    )
    bos = getattr(tok, "bos_id", 1)
    return [bos] + list(enc_fn("The capital of France is"))


def make_rep_prompt() -> list[int]:
    """Repetitive prompt (phrase twice) so the OmniSuffix drafter actually
    proposes drafts: with only the 6-token prompt in session, propose()
    returns draft_len=0 and the generate_stream spec loop never fires
    (verified live: verify_k_calls=0). P+P makes the session tail match the
    earlier copy, so propose() returns the phrase as drafts."""
    p = make_prompt()
    return p + p


def build_engine(suffix_spec: bool, cache_gib: float = 11.0, nc16_path: str = V6_PATH) -> NemoChonkEngine:
    return NemoChonkEngine(
        nc16_path=nc16_path,
        hsaco_dir=str(DEFAULT_HSACO_DIR),
        backend="loom_gpu",
        expert_cache_gib=cache_gib,
        enable_penumbra_lm_head=True,
        enable_suffix_spec=suffix_spec,
        suffix_max_draft_len=15,
        enable_warm_prefill=True,
        use_v5_rls_cache=True,
        enable_k1_megakernels=True,
        enable_spec_prefetch=True,
        enable_multiclass_slabs=True,
        max_rss_gib=16.0,
    )


def prefill(eng: NemoChonkEngine, prompt: list[int]) -> tuple[int, int]:
    """bench_k1_v5_72l.py prefill: mode=0 steps for prompt[:-1].

    returns (cur_tok, pos0) = (prompt[-1], len(prompt)-1).
    """
    eng.reset_state()
    for pos, tid in enumerate(prompt[:-1]):
        eng.decode_step.step_token(
            token_id=int(tid), token_pos=pos, abliterate=0,
            mode=NC16_DECODE_NO_LOGITS, cs_margin=0.0,
        )
    return int(prompt[-1]), len(prompt) - 1


def ref_continuation(eng: NemoChonkEngine, cur_tok: int, pos0: int, n: int) -> list[int]:
    """K=1 greedy reference: n step_token(mode=1) decode steps (bench protocol).

    advances decoder state by n positions; caller must re-prefill after.
    """
    ref = []
    cur = cur_tok
    for j in range(n):
        out_id, _uf, _s, _sl = eng.decode_step.step_token(
            token_id=int(cur), token_pos=pos0 + j, abliterate=False,
            mode=NC16_DECODE_GREEDY_CS, cs_margin=0.0,
        )
        ref.append(int(out_id))
        cur = int(out_id)
    return ref


def rss_swap() -> dict:
    out = {}
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(("VmRSS:", "VmHWM:", "VmSwap:")):
                out[line.split(":")[0]] = line.split(":", 1)[1].strip()
    return out


def accept_loop(ids: np.ndarray, ke: int, batch: list[int]) -> tuple[list[int], int]:
    """Mirror of engine/model_engine.py generate_stream verify accept loop."""
    emitted: list[int] = []
    acc = 0
    for i in range(ke - 1):
        pred_t = int(ids[i])
        if pred_t == int(batch[i + 1]):
            emitted.append(pred_t)
            acc += 1
        else:
            emitted.append(pred_t)
            break
    else:
        emitted.append(int(ids[ke - 1]))
    return emitted, acc


def run_row(eng: NemoChonkEngine, prompt: list[int], ref: list[int], K: int,
            al: int, vocab: int, tag: str) -> dict:
    """One verify-K row. al == K-1: full accept (draft = true continuation).
    al < K-1: draft deliberately wrong from draft index al on (partial accept).
    """
    cur_tok, pos0 = prefill(eng, prompt)

    batch = [cur_tok] + [ref[i] for i in range(K - 1)]
    if al < K - 1:
        for i in range(al, K - 1):
            batch[1 + i] = (ref[i] + 1) % vocab  # deliberately wrong draft

    t_v0 = time.perf_counter()
    ke, ids, _lgs, _uf = eng.decode_step.verify_k(
        batch, pos0, abliterate=False, mode=NC16_DECODE_GREEDY_CS,
        cs_margin=0.0, match_len=0,
    )
    t_v1 = time.perf_counter()
    ke = int(ke)
    ids = np.asarray(ids[:ke], dtype=np.int32)

    # per-position parity vs the K=1 reference (positions whose input matches
    # the sequential world: 0..K-1 full rows, 0..al partial rows)
    n_cmp = K if al == K - 1 else al + 1
    parity = ke >= n_cmp and all(int(ids[i]) == ref[i] for i in range(n_cmp))

    emitted, acc = accept_loop(ids, ke, batch)
    t_c0 = time.perf_counter()
    eng.decode_step.verify_commit(acc + 1, pos0)
    t_c1 = time.perf_counter()

    # continuation exactness after commit: next input emitted[-1] at
    # pos0+acc+1 must greedily produce ref[acc+1]
    cont_ok = None
    cont_tok = None
    if acc + 1 < len(ref):
        out_id, _uf, _s, _sl = eng.decode_step.step_token(
            token_id=int(emitted[-1]), token_pos=pos0 + acc + 1,
            abliterate=False, mode=NC16_DECODE_GREEDY_CS, cs_margin=0.0,
        )
        cont_tok = int(out_id)
        cont_ok = cont_tok == ref[acc + 1]

    ms_v = (t_v1 - t_v0) * 1000.0
    ms_c = (t_c1 - t_c0) * 1000.0
    n_tok = len(emitted)
    return {
        "tag": tag, "K": K, "AL": acc, "ke": ke,
        "parity": bool(parity), "continuation_ok": cont_ok,
        "continuation_tok": cont_tok,
        "ref_next": ref[acc + 1] if acc + 1 < len(ref) else None,
        "emitted": emitted, "n_emitted": n_tok,
        "ms_verify": round(ms_v, 3), "ms_commit": round(ms_c, 3),
        "ms_per_step": round(ms_v, 3),
        "tok_per_s": round(1000.0 * n_tok / max(ms_v + ms_c, 1e-9), 2),
    }


def mode_parity(eng: NemoChonkEngine) -> int:
    prompt = make_prompt()
    vocab = int(eng.cfg.vocab_size)
    cur_tok, pos0 = prefill(eng, prompt)
    print(f"prompt={prompt} cur_tok={cur_tok} pos0={pos0} vocab={vocab}", flush=True)

    # reference continuation (this IS the golden continuation when the
    # protocol matches bench_k1_v5_72l.py): need ref[0..16] for K=16 rows
    ref = ref_continuation(eng, cur_tok, pos0, 17)
    print(f"ref[0..16]={ref}", flush=True)
    print(f"ref[:10]==golden[:10]: {ref[:10] == GOLDEN12[:10]}", flush=True)

    rows = []
    rc = 0
    plan = [(1, 0), (2, 1), (4, 3), (8, 7), (16, 15),   # full accept (AL = K-1)
            (2, 0), (4, 2), (8, 6), (16, 7),          # partial (wrong drafts)
            (8, 4)]                                   # mission AL=4 tok/s row
    seen = set()
    for K, al in plan:
        if (K, al) in seen:
            continue
        seen.add((K, al))
        tag = f"K{K}_AL{al}{'_full' if al == K - 1 else '_partial'}"
        try:
            row = run_row(eng, prompt, ref, K, al, vocab, tag)
        except Exception as e:  # noqa: BLE001
            row = {"tag": tag, "K": K, "AL": al, "error": f"{type(e).__name__}: {e}"}
            rc = 1
        rows.append(row)
        print(json.dumps(row), flush=True)
        if not row.get("parity", False) or row.get("continuation_ok") is False:
            rc = 1

    stats = eng.decode_step.perf_stats()
    keep = {k: stats[k] for k in (
        "verify_k_calls", "verify_k_tokens_eval", "verify_k_tokens_accepted",
        "verify_k_mid_truncations", "verify_k_gdp_rollbacks", "verify_k_dsa_rollbacks",
        "verify_k_unique_experts", "verify_k_unique_cold_misses",
        "gpu_submits", "gpu_waits", "zero_copy_slab_reads", "bounce_slab_reads",
        "penumbra_lmh_hits", "penumbra_lmh_fallbacks",
        # #1091: intra-CB fusion visibility (gpu_submits alone cannot see it)
        "gpu_dispatches", "gpu_barriers", "vk_megakernel_blocks",
    ) if k in stats}
    summary = {"mode": "parity", "prompt": prompt, "ref": ref,
               "ref_is_golden": ref[:10] == GOLDEN12[:10], "rows": rows,
               "perf": keep, "rss": rss_swap(), "rc": rc}
    print("SUMMARY " + json.dumps(summary), flush=True)
    return rc


def run_genstream(eng: NemoChonkEngine, prompt: list[int], use_spec: bool,
                  n_tokens: int = 12) -> dict:
    # warm pass (seeds drafter corpus + expert pool), then measured run
    for _tok, _s in eng.generate_stream(
        prompt, SamplingParams(max_tokens=8, temperature=0.0),
        use_prefix_cache=False, use_suffix_spec=use_spec,
    ):
        pass
    eng.reset_state()
    perf0 = eng.decode_step.perf_stats()
    ids: list[int] = []
    misses = 0
    lat = []
    spec_steps = 0
    spec_drafted = 0
    spec_accepted = 0
    t0 = time.perf_counter()
    prev = t0
    for tok, stats in eng.generate_stream(
        prompt, SamplingParams(max_tokens=n_tokens, temperature=0.0),
        use_prefix_cache=False, use_suffix_spec=use_spec,
    ):
        now = time.perf_counter()
        lat.append(round((now - prev) * 1000.0, 2))
        prev = now
        ids.append(int(tok))
        misses += int(getattr(stats, "rls_misses", 0) or 0)
        spec_steps = int(getattr(stats, "suffix_spec_steps", 0) or 0)
        spec_drafted = int(getattr(stats, "suffix_spec_drafted", 0) or 0)
        spec_accepted = int(getattr(stats, "suffix_spec_accepted_draft", 0) or 0)
    total_ms = (time.perf_counter() - t0) * 1000.0
    perf = eng.decode_step.perf_stats()

    def delta(k: str):
        return (perf.get(k) or 0) - (perf0.get(k) or 0)

    return {
        "ids": ids, "golden": GOLDEN12, "match_golden": ids == GOLDEN12,
        "n_match": sum(1 for a, b in zip(ids, GOLDEN12) if a == b),
        "total_ms": round(total_ms, 1),
        "ms_per_tok": round(total_ms / max(len(ids), 1), 3),
        "per_tok_ms": lat, "rls_misses": misses,
        "suffix_spec_steps": spec_steps,
        "suffix_spec_drafted": spec_drafted,
        "suffix_spec_accepted_draft": spec_accepted,
        "verify_k_calls": delta("verify_k_calls"),
        "verify_k_tokens_eval": delta("verify_k_tokens_eval"),
        "verify_k_tokens_accepted": delta("verify_k_tokens_accepted"),
        "verify_k_gdp_rollbacks": delta("verify_k_gdp_rollbacks"),
        "verify_k_dsa_rollbacks": delta("verify_k_dsa_rollbacks"),
        "verify_k_mid_truncations": delta("verify_k_mid_truncations"),
        "gpu_submits": delta("gpu_submits"),
        "gpu_waits": delta("gpu_waits"),
        "gpu_dispatches": delta("gpu_dispatches"),
        "gpu_barriers": delta("gpu_barriers"),
        "vk_megakernel_blocks": delta("vk_megakernel_blocks"),
        "penumbra_lmh_hits": delta("penumbra_lmh_hits"),
        "penumbra_lmh_fallbacks": delta("penumbra_lmh_fallbacks"),
        "rss": rss_swap(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["parity", "e2e_k1", "e2e_spec"], required=True)
    ap.add_argument("--cache-gib", type=float, default=11.0)
    ap.add_argument("--nc16", type=str, default=V6_PATH)
    args = ap.parse_args()

    prompt = make_prompt()
    # build the repetitive prompt before engine init: loading the tokenizer
    # transients ~0.27 GiB and would trip the 16 GiB ram cap if done after
    rep = make_rep_prompt() if args.mode == "e2e_spec" else None
    if args.mode == "parity":
        eng = build_engine(suffix_spec=True, cache_gib=args.cache_gib, nc16_path=args.nc16)
        try:
            return mode_parity(eng)
        finally:
            eng.close()

    # e2e_k1 and e2e_spec share one engine (suffix spec on; the K=1 control
    # passes use_suffix_spec=False so the spec loop never fires)
    eng = build_engine(suffix_spec=True, cache_gib=args.cache_gib, nc16_path=args.nc16)
    try:
        if args.mode == "e2e_k1":
            out = run_genstream(eng, prompt, use_spec=False)
            out["mode"] = "e2e_k1"
            print("SUMMARY " + json.dumps(out), flush=True)
            return 0 if out["match_golden"] else 1
        # e2e_spec: repetitive prompt so the drafter proposes (draft_len > 0),
        # then prove the production generate_stream verify-K loop (seq branch
        # + verify_commit, incl. rollback when NC16_VERIFY_SEQ_EARLY=0) emits
        # bit-identical tokens to the pure K=1 control on the same prompt.
        print(f"rep_prompt={rep}", flush=True)
        out_ctrl = run_genstream(eng, rep, use_spec=False)
        out_ctrl["mode"] = "e2e_spec_ctrl"
        print("SUMMARY " + json.dumps(out_ctrl), flush=True)
        out_spec = run_genstream(eng, rep, use_spec=True)
        out_spec["mode"] = "e2e_spec"
        out_spec["ctrl_ids"] = out_ctrl["ids"]
        out_spec["match_ctrl"] = out_spec["ids"] == out_ctrl["ids"]
        print("SUMMARY " + json.dumps(out_spec), flush=True)
        ok = (out_spec["match_ctrl"] and out_spec["verify_k_calls"] > 0
              and out_ctrl["verify_k_calls"] == 0)
        return 0 if ok else 1
    finally:
        eng.close()


if __name__ == "__main__":
    raise SystemExit(main())
