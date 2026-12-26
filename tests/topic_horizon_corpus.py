#!/usr/bin/env python3
"""build the document manifest for the topic-horizon eviction-head dataset.

strictly document-disjoint, multi-phase, deterministic split:
  - every document is assigned to exactly one of train / val / test by
    sha256(path) -> u in [0,1), so the split is reproducible and depends on
    nothing but the path string,
  - phases: code (repo sources), reasoning (analysis reports with step-by-step
    derivations), prose (specs / narrative docs), tool_log (compiler + run
    logs),
  - each document contributes ONE contiguous token slice of --n-tok tokens at
    a deterministic offset inside the document, so a document cannot leak two
    different parts of itself into two splits.

usage:
  python tests/topic_horizon_corpus.py [--n-tok 600] [--per-phase 10] \
      [--out results/topic_horizon/manifest.json]
"""
import argparse
import glob
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, ".")
import numpy as np

from engine.config import DEFAULT_TEKKEN_PATH
from engine.tokenizer import TekkenTokenizer

REPO = Path(".").resolve()

# phase priority: first match wins (a .log is never "prose", etc.)
PHASE_RULES = [
    ("tool_log", ["results/*.log", "results/*/*.log"]),
    (
        "code",
        [
            "runtime/*.cc",
            "runtime/*.h",
            "engine/*.py",
            "kernels/gpu/*.loom",
            "include/*.h",
            "tests/*.cc",
            "tests/*.py",
        ],
    ),
    (
        "reasoning",
        [
            "results/algo_papers_playbook.md",
            "results/frontier_spec_2026.md",
            "results/npu_dsa_frontier.md",
            "results/*REPORT*.md",
            "results/*_REPORT.md",
            "results/*RESULTS*.md",
        ],
    ),
    ("prose", ["ARCHITECTURE_SPEC.md", "STATUS.md", "results/*.md"]),
]

SPLIT_CUTS = (0.60, 0.78)  # <0.60 train, <0.78 val, else test


def split_for(path: str) -> str:
    h = hashlib.sha256(path.encode()).digest()
    u = int.from_bytes(h[:8], "big") / 2.0**64
    if u < SPLIT_CUTS[0]:
        return "train"
    if u < SPLIT_CUTS[1]:
        return "val"
    return "test"


def offset_frac_for(path: str) -> float:
    h = hashlib.sha256(("off:" + path).encode()).digest()
    return int.from_bytes(h[:8], "big") / 2.0**64


def classify(path: str) -> str | None:
    for phase, globs in PHASE_RULES:
        for g in globs:
            if Path(path).match(g):
                return phase
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-tok", type=int, default=600)
    ap.add_argument("--per-phase", type=int, default=10)
    ap.add_argument("--min-bytes", type=int, default=6000)
    ap.add_argument("--out", type=Path, default=Path("results/topic_horizon/manifest.json"))
    args = ap.parse_args()

    cands: dict[str, list[str]] = {}
    for phase, globs in PHASE_RULES:
        cands[phase] = []
    seen = set()
    for phase, globs in PHASE_RULES:
        for g in globs:
            for p in sorted(glob.glob(g)):
                rp = os.path.relpath(p, REPO)
                if rp in seen or not os.path.isfile(rp):
                    continue
                if classify(rp) != phase:
                    continue
                if os.path.getsize(rp) < args.min_bytes:
                    continue
                seen.add(rp)
                cands[phase].append(rp)

    tok = TekkenTokenizer(DEFAULT_TEKKEN_PATH)
    docs = []
    totals = {"train": 0, "val": 0, "test": 0}
    for phase in [p for p, _ in PHASE_RULES]:
        picked = 0
        for rp in cands[phase]:
            if picked >= args.per_phase:
                break
            text = Path(rp).read_text(errors="replace")
            ids = tok.encode_text(text)
            n = len(ids)
            if n < args.n_tok + 16:
                continue
            off = int(offset_frac_for(rp) * (n - args.n_tok))
            doc = {
                "id": f"{phase}_{picked:02d}",
                "path": rp,
                "phase": phase,
                "split": split_for(rp),
                "start": off,
                "n_tok": args.n_tok,
                "doc_tokens": n,
            }
            docs.append(doc)
            totals[doc["split"]] += args.n_tok
            picked += 1
        if picked < args.per_phase:
            print(f"WARN phase {phase}: only {picked} docs (wanted {args.per_phase})", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"n_tok": args.n_tok, "docs": docs}, indent=1))
    print(f"manifest: {len(docs)} docs -> {args.out}", flush=True)
    for phase in [p for p, _ in PHASE_RULES]:
        rows = [d for d in docs if d["phase"] == phase]
        by = {s: sum(d["n_tok"] for d in rows if d["split"] == s) for s in totals}
        print(f"  {phase:9s} docs={len(rows):2d} tokens train/val/test = "
              f"{by['train']}/{by['val']}/{by['test']}", flush=True)
    print(f"  TOTAL tokens train/val/test = {totals['train']}/{totals['val']}/{totals['test']}"
          f"  ({sum(totals.values())} total)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
