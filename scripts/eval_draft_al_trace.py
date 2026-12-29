#!/usr/bin/env python3
"""Offline real-trace Draft AL evaluation on /home/q/Development/Scratch/trace_v7_scaled.

Reads NCTRACE2 shards (token_ids / flags / domain_ids only; h_block is skipped
so peak RSS stays tiny), splits into documents at FLAG_DOC_START / FLAG_TURN_END,
and evaluates:

  1. OmniSuffix-2026 acceptance length (AL) across max_draft_len,
     min_sam_match_len, breakeven_margin and use_repo_curve.
  2. DDTree width/depth (W_max = 1..4, max_nodes = 8/12/16) on a causal
     suffix n-gram draft distribution built from the trace itself.

Strictly CPU-only: HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="".
No /dev/kfd or /dev/accel/accel0 is opened.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.ddtree import build_ddtree
from engine.omni_suffix import OmniSpecConfig, OmniSuffixSpecEngine

TRACE_DIR = Path("/home/q/Development/Scratch/trace_v7_scaled")
SHARD_MAGIC = b"NCTRACE2"
SHARD_HEADER_BYTES = 128
FLAG_TURN_END = 1 << 0
FLAG_DOC_START = 1 << 3
H_DTYPE_FP8_SCALED = 0
H_DTYPE_BF16 = 1


def _rss_mib() -> float:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024.0
    return 0.0


def read_shard_tail(path: Path, want_experts: bool = False) -> Dict[str, np.ndarray]:
    """Reads token_ids/flags/domain_ids (+ optional expert_ids) without h_block."""
    with path.open("rb") as f:
        raw = f.read(SHARD_HEADER_BYTES)
        if raw[:8] != SHARD_MAGIC:
            raise ValueError(f"bad magic in {path}")
        (
            _magic, version, n_tokens, h_dim, h_dtype, h_stride, n_h_rows,
            n_moe_layers, topk, split_id, shard_idx, payload_bytes,
            payload_crc32, header_crc32,
        ) = struct.unpack("<8s10IQII", raw[:64])
        if version != 1:
            raise ValueError(f"unsupported version {version}")
        if (zlib.crc32(raw[:60]) & 0xFFFFFFFF) != header_crc32:
            raise ValueError(f"header crc32 mismatch in {path}")
        if h_dtype == H_DTYPE_FP8_SCALED:
            h_bytes = n_h_rows * h_dim + n_h_rows * 2
        elif h_dtype == H_DTYPE_BF16:
            h_bytes = n_h_rows * h_dim * 2
        else:
            raise ValueError(f"unknown h_dtype {h_dtype}")
        e_len = n_tokens * n_moe_layers * topk * 2
        tail_off = SHARD_HEADER_BYTES + h_bytes
        f.seek(tail_off)
        tail = f.read(e_len + n_tokens + n_tokens + n_tokens * 4)
        if len(tail) != e_len + n_tokens + n_tokens + n_tokens * 4:
            raise ValueError(f"short tail read in {path}")
    off = 0
    out: Dict[str, np.ndarray] = {}
    if want_experts:
        out["expert_ids"] = (
            np.frombuffer(tail[off : off + e_len], dtype=np.uint16)
            .reshape(n_tokens, n_moe_layers, topk)
            .copy()
        )
    off += e_len
    out["flags"] = np.frombuffer(tail[off : off + n_tokens], dtype=np.uint8).copy()
    off += n_tokens
    out["domain_ids"] = np.frombuffer(tail[off : off + n_tokens], dtype=np.uint8).copy()
    off += n_tokens
    out["token_ids"] = np.frombuffer(tail[off : off + n_tokens * 4], dtype=np.uint32).copy()
    out["n_tokens"] = np.array([n_tokens], dtype=np.int64)
    out["split_id"] = np.array([split_id], dtype=np.int64)
    return out


def load_docs(
    trace_dir: Path,
    split: str = "val",
    max_docs: int = 80,
    max_tokens_per_doc: int = 256,
    prompt_len: int = 64,
) -> List[List[int]]:
    shards = sorted(trace_dir.glob(f"shard_{split}_*.nctrace2"))
    docs: List[List[int]] = []
    for shard in shards:
        data = read_shard_tail(shard, want_experts=False)
        toks = data["token_ids"].astype(np.int64)
        flags = data["flags"]
        starts = [0]
        for i in range(1, len(toks)):
            if (int(flags[i]) & FLAG_DOC_START) or (int(flags[i - 1]) & FLAG_TURN_END):
                starts.append(i)
        starts.append(len(toks))
        for a, b in zip(starts[:-1], starts[1:]):
            if b - a < prompt_len + 8:
                continue
            seg = toks[a : min(b, a + max_tokens_per_doc)].tolist()
            docs.append(seg)
            if len(docs) >= max_docs:
                return docs
    return docs


def eval_omni_config(
    docs: Sequence[Sequence[int]],
    cfg: OmniSpecConfig,
    prompt_len: int = 64,
    corpus_tokens: Sequence[int] | None = None,
) -> Dict[str, float]:
    eng = OmniSuffixSpecEngine(cfg)
    try:
        if corpus_tokens:
            eng.add_corpus(list(corpus_tokens))
        steps = drafted = accepted = emitted = 0
        source_counts = [0, 0, 0, 0, 0]
        for doc in docs:
            eng.reset(clear_corpus=False, clear_persistent_recap=False)
            prompt = list(doc[:prompt_len])
            eng.append_session(prompt, is_prompt=True)
            pos = prompt_len
            n = len(doc)
            while pos < n:
                prop = eng.propose()
                remaining = n - pos
                d = min(prop.draft_len, max(0, remaining - 1))
                acc = 0
                for i in range(d):
                    if prop.tokens[i] == doc[pos + i]:
                        acc += 1
                    else:
                        break
                emit = acc + 1
                if emit > remaining:
                    emit = remaining
                eng.observe(prop.source, prop.match_len, d, acc, emit)
                eng.append_session(list(doc[pos : pos + emit]), is_prompt=False)
                steps += 1
                drafted += d
                accepted += acc
                emitted += emit
                source_counts[int(prop.source)] += 1
                pos += emit
        st = eng.stats()
        al = emitted / max(steps, 1)
        return {
            "steps": steps,
            "drafted": drafted,
            "accepted": accepted,
            "emitted": emitted,
            "al": al,
            "accepted_per_step": accepted / max(steps, 1),
            "draft_accept_rate": accepted / max(drafted, 1),
            "spec_active_frac": st.spec_active_steps / max(steps, 1),
            "memory_mib": st.memory_mib,
            "source_counts": source_counts,
        }
    finally:
        eng.close()


def _suffix_topm(
    index: Dict[Tuple[int, ...], Counter],
    context: Sequence[int],
    order: int,
    top_m: int,
) -> List[Tuple[int, float]]:
    if len(context) < order:
        return []
    key = tuple(int(t) for t in context[-order:])
    cnt = index.get(key)
    if not cnt:
        return []
    total = sum(cnt.values())
    if total <= 0:
        return []
    items = cnt.most_common(top_m)
    return [(int(tok), float(c) / float(total)) for tok, c in items]


def eval_tree_config(
    docs: Sequence[Sequence[int]],
    w_max: int,
    max_nodes: int,
    order: int = 4,
    top_m: int = 4,
    prompt_len: int = 64,
) -> Dict[str, float]:
    """Causal suffix n-gram draft tree evaluated against the real trace."""
    steps = accepted = emitted = drafted_nodes = 0
    for doc in docs:
        index: Dict[Tuple[int, ...], Counter] = defaultdict(Counter)
        # Seed the index with the prompt (causal: only tokens already seen).
        for i in range(order, prompt_len):
            index[tuple(int(t) for t in doc[i - order : i])][int(doc[i])] += 1
        pos = prompt_len
        n = len(doc)
        while pos < n:
            root = int(doc[pos - 1])
            # Per-depth top-M distributions (DFlash2-style diffusion drafter):
            # follow the greedy suffix chain to condition each depth.
            ctx = list(doc[max(0, pos - order) : pos])
            top_m_dists: List[List[Tuple[int, float]]] = []
            for _depth in range(1, 16):
                dist = _suffix_topm(index, ctx, order, top_m)
                if not dist:
                    break
                top_m_dists.append(dist)
                ctx = (ctx + [dist[0][0]])[-order:]
            if not top_m_dists:
                # No suffix match: K=1 fallback step.
                steps += 1
                emitted += 1
                pos += 1
                if pos - 1 >= order:
                    index[tuple(int(t) for t in doc[pos - 1 - order : pos - 1])][int(doc[pos - 1])] += 1
                continue
            tree = build_ddtree(
                root_token=root,
                top_m_dists=top_m_dists,
                max_nodes=max_nodes,
                max_leaves=w_max,
            )
            # Greedy tree verification against the real continuation.
            cur = 0
            acc = 0
            for depth in range(1, tree.max_depth + 1):
                if pos + depth - 1 >= n:
                    break
                target = int(doc[pos + depth - 1])
                nxt = -1
                for ch in tree.children[cur]:
                    if tree.token_ids[ch] == target:
                        nxt = ch
                        break
                if nxt < 0:
                    break
                cur = nxt
                acc += 1
            emit = min(acc + 1, n - pos)
            steps += 1
            accepted += acc
            emitted += emit
            drafted_nodes += tree.num_nodes - 1
            pos += emit
            # Update the causal index with the consumed tokens.
            for j in range(pos - emit, pos):
                if j >= order:
                    index[tuple(int(t) for t in doc[j - order : j])][int(doc[j])] += 1
    return {
        "steps": steps,
        "accepted": accepted,
        "emitted": emitted,
        "al": emitted / max(steps, 1),
        "accepted_per_step": accepted / max(steps, 1),
        "drafted_nodes_per_step": drafted_nodes / max(steps, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-dir", type=Path, default=TRACE_DIR)
    ap.add_argument("--split", default="val")
    ap.add_argument("--max-docs", type=int, default=60)
    ap.add_argument("--max-tokens-per-doc", type=int, default=192)
    ap.add_argument("--prompt-len", type=int, default=64)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "hc05_draft_al_trace.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    docs = load_docs(
        args.trace_dir,
        split=args.split,
        max_docs=args.max_docs,
        max_tokens_per_doc=args.max_tokens_per_doc,
        prompt_len=args.prompt_len,
    )
    if not docs:
        print("no documents loaded", file=sys.stderr)
        return 1
    total_tokens = sum(len(d) for d in docs)
    print(
        f"loaded {len(docs)} docs / {total_tokens} tokens from {args.trace_dir} "
        f"({args.split}) rss={_rss_mib():.1f} MiB",
        flush=True,
    )

    # Optional warm corpus from the train split (first 32k tokens).
    corpus_tokens: List[int] = []
    train_shards = sorted(args.trace_dir.glob("shard_train_*.nctrace2"))
    if train_shards:
        d0 = read_shard_tail(train_shards[0], want_experts=False)
        corpus_tokens = d0["token_ids"][:32768].astype(np.int64).tolist()

    # 1. OmniSuffix grid (corpus and repo-curve are independent dimensions).
    omni_grid = []
    max_draft_lens = [4, 8, 12, 15] if not args.quick else [8, 15]
    min_match_lens = [1, 2, 3, 4, 6] if not args.quick else [2, 4]
    margins = [1.0, 1.025] if not args.quick else [1.025]
    repo_curves = [False, True] if not args.quick else [False]
    corpus_modes = [False, True] if not args.quick else [False]
    for mdl in max_draft_lens:
        for mml in min_match_lens:
            for margin in margins:
                for rc in repo_curves:
                    for use_corpus in corpus_modes:
                        cfg = OmniSpecConfig(
                            max_draft_len=mdl,
                            min_sam_match_len=mml,
                            breakeven_margin=margin,
                            use_repo_curve=rc,
                        )
                        res = eval_omni_config(
                            docs, cfg, prompt_len=args.prompt_len,
                            corpus_tokens=corpus_tokens if use_corpus else None,
                        )
                        res.update(
                            {"max_draft_len": mdl, "min_sam_match_len": mml,
                             "breakeven_margin": margin, "use_repo_curve": rc,
                             "use_corpus": use_corpus}
                        )
                        omni_grid.append(res)
                        print(
                            f"omni mdl={mdl:2d} mml={mml} margin={margin:.3f} rc={int(rc)} "
                            f"corpus={int(use_corpus)} AL={res['al']:.3f} "
                            f"acc/step={res['accepted_per_step']:.3f} "
                            f"draft_acc={res['draft_accept_rate']:.3f} "
                            f"active={res['spec_active_frac']:.3f} mem={res['memory_mib']:.1f}MiB",
                            flush=True,
                        )

    # 2. DDTree width/depth grid.
    tree_grid = []
    w_maxes = [1, 2, 3, 4] if not args.quick else [1, 2, 4]
    node_caps = [8, 12, 16] if not args.quick else [16]
    for w in w_maxes:
        for mn in node_caps:
            res = eval_tree_config(
                docs, w_max=w, max_nodes=mn, prompt_len=args.prompt_len
            )
            res.update({"w_max": w, "max_nodes": mn})
            tree_grid.append(res)
            print(
                f"tree W_max={w} nodes={mn:2d} AL={res['al']:.3f} "
                f"acc/step={res['accepted_per_step']:.3f} "
                f"nodes/step={res['drafted_nodes_per_step']:.2f}",
                flush=True,
            )

    best_omni = max(omni_grid, key=lambda r: r["al"])
    best_tree = max(tree_grid, key=lambda r: r["al"])
    baseline_omni = next(
        (r for r in omni_grid
         if r["max_draft_len"] == 15 and r["min_sam_match_len"] == 4
         and abs(r["breakeven_margin"] - 1.025) < 1e-9
         and not r["use_repo_curve"] and not r["use_corpus"]),
        omni_grid[0],
    )
    baseline_tree = next(
        (r for r in tree_grid if r["w_max"] == 1 and r["max_nodes"] == 16),
        tree_grid[0],
    )
    report = {
        "trace_dir": str(args.trace_dir),
        "split": args.split,
        "n_docs": len(docs),
        "total_tokens": total_tokens,
        "prompt_len": args.prompt_len,
        "corpus_tokens": len(corpus_tokens),
        "omni_grid": omni_grid,
        "tree_grid": tree_grid,
        "best_omni": best_omni,
        "best_tree": best_tree,
        "baseline_omni": baseline_omni,
        "baseline_tree": baseline_tree,
        "omni_al_lift": best_omni["al"] - baseline_omni["al"],
        "tree_al_lift": best_tree["al"] - baseline_tree["al"],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "peak_rss_mib": round(_rss_mib(), 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(
        f"BEST omni AL={best_omni['al']:.3f} (baseline {baseline_omni['al']:.3f}, "
        f"lift {report['omni_al_lift']:+.3f}) cfg=mdl{best_omni['max_draft_len']}/"
        f"mml{best_omni['min_sam_match_len']}/margin{best_omni['breakeven_margin']}/"
        f"rc{int(best_omni['use_repo_curve'])}/corpus{int(best_omni['use_corpus'])}",
        flush=True,
    )
    print(
        f"BEST tree AL={best_tree['al']:.3f} (baseline {baseline_tree['al']:.3f}, "
        f"lift {report['tree_al_lift']:+.3f}) cfg=W{best_tree['w_max']}/"
        f"nodes{best_tree['max_nodes']}",
        flush=True,
    )
    print(f"wrote {args.out} in {report['elapsed_sec']}s rss={report['peak_rss_mib']} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
