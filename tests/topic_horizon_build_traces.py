#!/usr/bin/env python3
"""build bench_hopt_replay trace files (idx / inp / H_28L) from captures.

bench_hopt_replay (tests/bench_hopt_replay.cc) reads three files per trace
name, with kTok = 4096 fixed at compile time:
  <bin-dir>/idx_28l_<name>.bin   int16 [28][4096][10]  (layer-major top-k ids)
  <bin-dir>/inp_<name>.bin       int64 [4096]          (input token ids)
  <h-dir>/H_28L_<name>.npy       uint16 [28][4096][768] (bf16 MoE latents)

two sources:
  --src captures : results/topic_horizon/taps/<split>/*.npz produced by
                   tests/topic_horizon_capture.py (router + h_bf16 + tokids),
                   assembled into exactly 4096-token multi-document sessions.
                   documents never cross a split boundary.
  --src npz      : the published routing_28L_{decode,prefill}.npz + H_28L
                   probes, used to re-verify bench calibration (83.72% /
                   91.59% on the original decode trace).

session assembly (captures): phases are visited round-robin, taking 800 tokens
(one whole document slice) per visit for th_test / th_val and 256-token chunks
for th_switch, so every trace mixes all four phases and th_switch is a pure
phase-switch stress case. a document's tokens are never split across two traces
of different splits.

usage:
  python tests/topic_horizon_build_traces.py --src captures \
      --manifest results/topic_horizon/manifest.json \
      --taps results/topic_horizon/taps --bin-dir /tmp/th_replay \
      --h-dir results/topic_horizon/h
  python tests/topic_horizon_build_traces.py --src npz --bin-dir /tmp/th_replay
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

KTOK = 4096
KL = 28
KK = 10
KDIM = 768
PHASES = ("code", "reasoning", "prose", "tool_log")


def write_trace(bin_dir: Path, h_dir: Path, name: str, idx: np.ndarray,
                inp: np.ndarray, h_bf16: np.ndarray) -> None:
    """idx: [28, 4096, 10] int16, inp: [4096] int64, h: [28, 4096, 768] uint16."""
    assert idx.shape == (KL, KTOK, KK), idx.shape
    assert inp.shape == (KTOK,), inp.shape
    assert h_bf16.shape == (KL, KTOK, KDIM), h_bf16.shape
    bin_dir.mkdir(parents=True, exist_ok=True)
    h_dir.mkdir(parents=True, exist_ok=True)
    idx.astype(np.int16).tofile(bin_dir / f"idx_28l_{name}.bin")
    inp.astype(np.int64).tofile(bin_dir / f"inp_{name}.bin")
    np.save(h_dir / f"H_28L_{name}.npy",
            np.ascontiguousarray(h_bf16.astype(np.uint16)))
    print(f"  wrote {name}: idx {idx.nbytes} B, inp {inp.nbytes} B, "
          f"h {h_bf16.nbytes} B -> {bin_dir} / {h_dir}", flush=True)


def load_doc(path: Path) -> dict:
    z = np.load(path, allow_pickle=True)
    return {
        "router": z["router"].astype(np.int16),      # [M,28,topk]
        "tokids": z["tokids"].astype(np.int64),      # [M]
        "h_bf16": z["h_bf16"].astype(np.uint16),     # [M,28,768]
        "phase": str(z["phase"]),
        "split": str(z["split"]),
        "id": path.stem,
    }


def assemble(docs: list[dict], chunk: int) -> dict:
    """Round-robin over phases, taking `chunk` tokens at a time (chunk >= 800
    consumes whole documents), until exactly KTOK tokens are assembled.
    Documents are never split across two traces of different splits."""
    cursor = {p: 0 for p in PHASES}          # next doc index inside each phase
    pos = {i: 0 for i in range(len(docs))}   # token cursor inside each doc
    by_phase = {p: [] for p in PHASES}
    for i, d in enumerate(docs):
        by_phase[d["phase"]].append(i)
    for p in PHASES:
        by_phase[p].sort(key=lambda i: docs[i]["id"])
    idx_parts, inp_parts, h_parts, plan = [], [], [], []
    total = 0
    pi = 0
    guard = 0
    while total < KTOK and guard < 5000:
        guard += 1
        phase = PHASES[pi % len(PHASES)]
        pi += 1
        lst = by_phase[phase]
        if not lst:
            continue
        di = lst[cursor[phase] % len(lst)]
        cursor[phase] += 1
        d = docs[di]
        avail = d["router"].shape[0] - pos[di]
        if avail <= 0:
            continue
        k = min(chunk, avail, KTOK - total)
        s0 = pos[di]
        idx_parts.append(d["router"][s0 : s0 + k])
        inp_parts.append(d["tokids"][s0 : s0 + k])
        h_parts.append(d["h_bf16"][s0 : s0 + k])
        pos[di] += k
        total += k
        plan.append(f"{phase}:{d['id']}[{k}]")
    assert total == KTOK, f"assembled {total} tokens, need {KTOK}"
    idx_cat = np.concatenate(idx_parts, axis=0)      # [4096,28,topk]
    inp_cat = np.concatenate(inp_parts, axis=0)
    h_cat = np.concatenate(h_parts, axis=0)          # [4096,28,768]
    idx = np.zeros((KL, KTOK, KK), dtype=np.int16)
    idx[:, :, : idx_cat.shape[2]] = np.transpose(idx_cat, (1, 0, 2))
    return {"idx": idx, "inp": inp_cat, "h": np.transpose(h_cat, (1, 0, 2)),
            "plan": plan}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", choices=("captures", "npz"), default="captures")
    ap.add_argument("--manifest", type=Path, default=Path("results/topic_horizon/manifest.json"))
    ap.add_argument("--taps", type=Path, default=Path("results/topic_horizon/taps"))
    ap.add_argument("--bin-dir", type=Path, default=Path("/tmp/th_replay"))
    ap.add_argument("--h-dir", type=Path, default=Path("results/topic_horizon/h"))
    ap.add_argument("--npz-dir", type=Path,
                    default=Path("/home/q/Development/Scratch/mxfp4-entropy-probe"))
    args = ap.parse_args()

    if args.src == "npz":
        for name in ("decode", "prefill"):
            z = np.load(args.npz_dir / f"routing_28L_{name}.npz", allow_pickle=True)
            idx = z["IDX"].astype(np.int16)                   # [28,4096,10]
            inp = z["input_ids"].astype(np.int64)
            h16 = np.load(args.npz_dir / f"H_28L_{name}.npy", mmap_mode="r")
            write_trace(args.bin_dir, args.h_dir, name, idx, inp, np.array(h16))
        return 0

    manifest = json.loads(args.manifest.read_text())
    by_split: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for d in manifest["docs"]:
        p = args.taps / d["split"] / f"{d['id']}.npz"
        if not p.exists():
            print(f"  [warn] missing capture {p}", flush=True)
            continue
        by_split[d["split"]].append(load_doc(p))

    for split in ("train", "val", "test"):
        n = sum(x["router"].shape[0] for x in by_split[split])
        print(f"{split}: {len(by_split[split])} docs, {n} tokens", flush=True)

    for split, name, chunk in (("test", "th_test", 800), ("test", "th_switch", 256),
                              ("val", "th_val", 800)):
        docs = [dict(d) for d in by_split[split]]
        n = sum(x["router"].shape[0] for x in docs)
        if n < KTOK:
            print(f"  [warn] split {split} has only {n} tokens < {KTOK}; skipping {name}",
                  flush=True)
            continue
        a = assemble(docs, chunk)
        write_trace(args.bin_dir, args.h_dir, name, a["idx"], a["inp"], a["h"])
        print(f"  {name} plan: {' | '.join(a['plan'])}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
