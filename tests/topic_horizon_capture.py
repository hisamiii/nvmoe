#!/usr/bin/env python3
"""teacher-forced multi-document tap capture for the topic-horizon eviction head.

Extends tests/tlwu_capture_taps.py (which captures 3 fixed prompts) into a
document-manifest driver: for every document in results/topic_horizon/
manifest.json it teacher-forces ONE contiguous token slice through the v5 GPU
engine with the 0-FLOP 5-tap hook on, and saves the aligned
(ws.x_norm taps, 28L router expert IDs) rows.

why teacher forcing is enough: the taps and the router IDs of position i are a
pure function of the tokens at positions <= i, so feeding real document tokens
gives the model's real activation at every position. no sampling, no drift,
no wasted decode.

split hygiene: the manifest assigns whole documents to train/val/test
(sha256(path) based); this driver never mixes a document's tokens across
splits and never touches the val/test documents' statistics at train time.

usage:
  NC16_TAP_CAPTURE=1 python tests/topic_horizon_capture.py \
      [--manifest results/topic_horizon/manifest.json] \
      [--out-dir results/topic_horizon/taps] [--limit 2] [--mode 1]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")
import numpy as np

os.environ.setdefault("NC16_TAP_CAPTURE", "1")

from engine.config import (
    DEFAULT_NC16_PATH,
    DEFAULT_HSACO_DIR,
    DEFAULT_TEKKEN_PATH,
    HARD_RSS_CAP_GIB,
)
from engine.model_engine import NemoChonkEngine
from engine.tokenizer import TekkenTokenizer

TAP_SUBLAYERS = (5, 21, 39, 57, 72)


def wait_for_gpu_free(timeout_s: float = 600.0) -> None:
    """Wait until no EXTERNAL process holds /dev/kfd and gpu_busy == 0%."""
    import subprocess

    t0 = time.monotonic()
    while True:
        res = subprocess.run(["fuser", "/dev/kfd"], capture_output=True, text=True)
        pids = [p for p in res.stdout.split() if p.isdigit() and int(p) != os.getpid()]
        busy = 0
        for p in Path("/sys/class/drm").glob("card*/device/gpu_busy_percent"):
            try:
                busy = max(busy, int(p.read_text().strip()))
            except OSError:
                pass
        if not pids and busy == 0:
            return
        if time.monotonic() - t0 > timeout_s:
            raise RuntimeError(f"/dev/kfd held by pids={pids} or gpu_busy={busy}%")
        time.sleep(0.5)


def read_status_kb(field: str) -> int:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(field + ":"):
                return int(line.split()[1])
    return 0


def capture_doc(eng, token_ids, mode: int) -> dict:
    """Teacher-force token_ids through the engine, collect one row per token."""
    eng.reset_state()
    M = len(token_ids)
    xs = np.empty((M, 5, 3072), dtype=np.float32)
    hs = np.empty((M, 28, 768), dtype=np.float32)
    rs = np.empty((M, 28, 16), dtype=np.int32)
    ms = np.empty((M, 8), dtype=np.int32)
    out_tok = np.empty(M, dtype=np.int32)
    lat = np.empty(M, dtype=np.float64)
    for i, tid in enumerate(token_ids):
        t0 = time.perf_counter()
        out, *_ = eng.decode_step.step_token(int(tid), i, False, mode, 0.0)
        lat[i] = (time.perf_counter() - t0) * 1000.0
        x, r, m = eng.decode_step.read_taps()
        xs[i] = x
        rs[i] = r
        ms[i] = m
        hs[i] = eng.decode_step.read_taps_h()
        out_tok[i] = int(out)
    return {"xnorm": xs, "h_lat": hs, "router": rs, "meta": ms,
            "out_tok": out_tok, "lat_ms": lat}


def to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """Exact bf16 bit pattern of a float32 array (values here are already
    bf16-rounded by the engine, so this is lossless)."""
    return (x.view(np.uint32) >> 16).astype(np.uint16)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path("results/topic_horizon/manifest.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/topic_horizon/taps"))
    ap.add_argument("--limit", type=int, default=0, help="only the first N docs (pilot)")
    ap.add_argument("--only-split", default="", help="restrict to one split")
    ap.add_argument("--mode", type=int, default=1, help="decode mode (1=GREEDY_CS, 0=NO_LOGITS)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text())
    docs = manifest["docs"]
    if args.only_split:
        docs = [d for d in docs if d["split"] == args.only_split]
    if args.limit:
        docs = docs[: args.limit]

    wait_for_gpu_free()
    dpm = Path("/sys/class/drm/card0/device/power_dpm_force_performance_level")
    if dpm.exists():
        print(f"dpm: {dpm.read_text().strip()}", flush=True)

    tok = TekkenTokenizer(DEFAULT_TEKKEN_PATH)
    eng = None
    for attempt in range(40):
        try:
            eng = NemoChonkEngine(
                nc16_path=str(DEFAULT_NC16_PATH),
                hsaco_dir=str(DEFAULT_HSACO_DIR),
                backend="loom_gpu",
                expert_cache_gib=11.0,
                enable_penumbra_lm_head=True,
                enable_suffix_spec=False,
                enable_warm_prefill=True,
                use_v5_rls_cache=True,
                enable_k1_megakernels=True,
                enable_spec_prefetch=True,
                enable_multiclass_slabs=True,
                max_rss_gib=HARD_RSS_CAP_GIB,
                tap_capture=True,
            )
            break
        except RuntimeError as e:
            if "GPU busy" in str(e) or "Refusing to open" in str(e):
                print(f"gpu busy (attempt {attempt}); waiting 15s ...", flush=True)
                time.sleep(15.0)
            else:
                raise
    if eng is None:
        raise RuntimeError("could not open GPU after retries")
    mem = eng.memory_budget_breakdown()
    print(f"engine up: slots={mem['slab_slots']} live={mem['live_total_gib']:.2f} GiB "
          f"peak={mem['peak_total_gib']:.2f} GiB tap_capture={eng.tap_capture}", flush=True)
    assert mem["live_total_gib"] <= HARD_RSS_CAP_GIB, f"OOM on init: {mem}"

    n_done = 0
    t_start = time.monotonic()
    total_tokens = 0
    for d in docs:
        out_path = args.out_dir / d["split"] / f"{d['id']}.npz"
        if out_path.exists() and not args.overwrite:
            print(f"skip {d['id']} (exists)", flush=True)
            continue
        text = Path(d["path"]).read_text(errors="replace")
        ids = tok.encode_text(text)
        s = int(d["start"])
        slice_ids = ids[s : s + int(d["n_tok"])]
        # tap row i is produced by position i of this slice
        t0 = time.monotonic()
        cap = capture_doc(eng, slice_ids, args.mode)
        dt = time.monotonic() - t0
        M = len(slice_ids)
        x, r, m = cap["xnorm"], cap["router"], cap["meta"]
        # ---- sanity: meta alignment, tap liveness, router range ----
        ok = True
        for i in range(M):
            if int(m[i, 0]) != int(slice_ids[i]) or int(m[i, 1]) != i:
                print(f"  SANITY FAIL {d['id']} row {i}: meta=({m[i,0]},{m[i,1]}) "
                      f"tok={slice_ids[i]}", flush=True)
                ok = False
                break
        norms = np.linalg.norm(x.reshape(M, 5, -1), axis=-1)
        if not np.isfinite(x).all() or float(norms.mean()) <= 0:
            print(f"  SANITY FAIL {d['id']}: non-finite or dead taps", flush=True)
            ok = False
        if int(r.min()) < 0 or int(r.max()) >= 512:
            print(f"  SANITY FAIL {d['id']}: router ids out of range "
                  f"[{int(r.min())},{int(r.max())}]", flush=True)
            ok = False
        topk = int(m[0, 3]) if M else 0
        # model/natural-text alignment: the model's greedy next token at row i
        # equals the document's own token at row i+1
        n_out = int((cap["out_tok"][:-1] == np.asarray(slice_ids[1:], dtype=np.int32)).sum())
        h = cap["h_lat"]
        h_live = float((np.abs(h).max(axis=2) > 0).mean())
        if h_live < 0.999 or not np.isfinite(h).all():
            print(f"  SANITY FAIL {d['id']}: h_lat mirror live={h_live:.3f} "
                  f"(1-CB path tokens leave no host mirror)", flush=True)
            ok = False
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            out_path,
            xnorm=x.astype(np.float16),
            h_bf16=to_bf16_u16(h),
            router=r[:, :, : max(topk, 1)].astype(np.int16),
            meta=m,
            tokids=np.asarray(slice_ids, dtype=np.int32),
            out_tok=cap["out_tok"],
            lat_ms=cap["lat_ms"],
            path=np.asarray(d["path"]),
            phase=np.asarray(d["phase"]),
            split=np.asarray(d["split"]),
        )
        n_done += 1
        total_tokens += M
        rss = read_status_kb("VmRSS") / (1024.0 * 1024.0)
        swap = read_status_kb("VmSwap")
        print(
            f"[{n_done}/{len(docs)}] {d['phase']:9s} {d['split']:5s} {d['id']:14s} "
            f"M={M:4d} tok {dt:6.1f}s {1000*dt/M:6.2f} ms/tok "
            f"p50={np.median(cap['lat_ms']):5.2f} tapslot-norms="
            f"{[round(float(norms[:,s].mean()),1) for s in range(5)]} topk={topk} "
            f"h_live={h_live:.3f} model-agree={n_out}/{max(M-1,1)} rss={rss:.2f}GiB "
            f"swap={swap}KiB {'OK' if ok else 'FAIL'}",
            flush=True,
        )
        if rss > HARD_RSS_CAP_GIB:
            raise RuntimeError(f"RSS {rss:.2f} GiB over hard cap {HARD_RSS_CAP_GIB}")
        if not ok:
            raise RuntimeError(f"sanity failed on {d['id']}")

    el = time.monotonic() - t_start
    print(f"\ncaptured {n_done} docs / {total_tokens} tokens in {el:.0f}s "
          f"({1000*el/max(total_tokens,1):.2f} ms/tok) -> {args.out_dir}", flush=True)
    hwm = read_status_kb("VmHWM") / (1024.0 * 1024.0)
    print(f"peak VmHWM={hwm:.2f} GiB (cap {HARD_RSS_CAP_GIB}) "
          f"swap={read_status_kb('VmSwap')} KiB", flush=True)
    eng.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
