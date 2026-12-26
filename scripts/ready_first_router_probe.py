#!/usr/bin/env python3
# Copyright 2026 NemoChonk-16G Contributors
# Tiny low-rank residual router probe (L -> L+1/L+2/L+3).
#
# Fits a low-rank predictor 768 -> r -> 512 strictly on H_28L_prefill.npy +
# routing_28L_prefill.npz, and evaluates strictly held-out on
# H_28L_decode.npy + routing_28L_decode.npz. The probe predicts, from the
# hidden state at MoE layer L of token t, the top-10 routed experts of layers
# L+1..L+3 of the SAME token, giving io_uring 1-3 layers of prefetch runway.
#
# Architectures:
#   independent: per (source layer L, horizon d) ridge -> truncated-SVD
#                rank-r factorization W1 (768xr), W2 (rx512).
#   shared:      per source layer L one trunk 768->r shared across horizons,
#                with one r->512 head per horizon (reduced-rank regression on
#                the concatenated [Y_{L+1} | Y_{L+2} | Y_{L+3}] targets).
#
# Exports (for tests/bench_ready_first_moe.cc):
#   <out>_pred_idx.bin   int16  [28][3][4096][10] predicted top-10 expert ids
#   <out>_pred_score.bin float32[28][3][4096][10] predicted scores (rank order)
#   <out>_weights.npz    probe weights + config for RAM accounting
#
# Runs under nice -n 10, peak RSS well under the 2.0 GiB cap, 0% GPU/NPU.

import argparse
import json
import os
import sys
import time

import numpy as np

TRACE_DIR = "/home/q/Development/Scratch/mxfp4-entropy-probe"
N_LAYERS = 28
N_EXPERTS = 512
TOPK = 10
D_MODEL = 768
HORIZONS = (1, 2, 3)


def log(msg):
    print(msg, flush=True)


def bf16_to_f32(u16):
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def load_trace(name):
    h = np.load(os.path.join(TRACE_DIR, f"H_28L_{name}.npy"), mmap_mode="r")
    r = np.load(os.path.join(TRACE_DIR, f"routing_28L_{name}.npz"))
    idx = r["IDX"].astype(np.int32)  # [28, 4096, 10]
    return h, idx, r["input_ids"].astype(np.int64)


def multihot(idx_row, n_exp=N_EXPERTS):
    # idx_row: [n_tok, 10] -> [n_tok, n_exp] float32 multi-hot
    n_tok = idx_row.shape[0]
    y = np.zeros((n_tok, n_exp), dtype=np.float32)
    np.put_along_axis(y, idx_row, 1.0, axis=1)
    return y


def fit_rrr(x, y, rank, lam):
    """Reduced-rank ridge regression: returns W1 [d, r], W2 [r, n_exp]."""
    n, d = x.shape
    a = x.T @ x
    a[np.diag_indices_from(a)] += lam
    b = x.T @ y
    w = np.linalg.solve(a, b)  # [d, n_exp]
    # Truncated SVD -> rank-r factorization (balanced sqrt split).
    u, s, vt = np.linalg.svd(w, full_matrices=False)
    r = min(rank, s.shape[0])
    sq = np.sqrt(s[:r]).astype(np.float32)
    w1 = (u[:, :r] * sq).astype(np.float32)      # [d, r]
    w2 = (sq[:, None] * vt[:r]).astype(np.float32)  # [r, n_exp]
    return w1, w2


def topk_sets(scores, k):
    """scores: [n_tok, n_exp] -> int32 [n_tok, k] top-k indices (score desc)."""
    n_tok = scores.shape[0]
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    row_scores = np.take_along_axis(scores, part, axis=1)
    order = np.argsort(-row_scores, axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1).astype(np.int32)


def recall_at(pred, true, k):
    """mean |P_k intersect T_10| / 10 over tokens; pred [n,k], true [n,10]."""
    n = pred.shape[0]
    hits = 0
    for i in range(n):
        hits += len(set(pred[i].tolist()) & set(true[i].tolist()))
    return hits / (n * 10.0)


def precision_at(pred, true, k):
    n = pred.shape[0]
    hits = 0
    for i in range(n):
        hits += len(set(pred[i].tolist()) & set(true[i].tolist()))
    return hits / (n * float(k))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["independent", "shared"], default="shared")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lam", type=float, default=100.0)
    ap.add_argument("--eval-start", type=int, default=2048,
                    help="held-out decode eval window start token")
    ap.add_argument("--out", default="",
                    help="output prefix for exported predictions/weights")
    ap.add_argument("--skip-export", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    log(f"[probe] arch={args.arch} rank={args.rank} lam={args.lam}")
    h_pre, idx_pre, ids_pre = load_trace("prefill")
    h_dec, idx_dec, ids_dec = load_trace("decode")
    n_tok = idx_pre.shape[1]
    assert n_tok == 4096 and idx_dec.shape[1] == 4096

    # ---- fit strictly on prefill ----
    # pairs: (source layer l, horizon d) with l + d < 28
    pairs = [(l, d) for l in range(N_LAYERS) for d in HORIZONS if l + d < N_LAYERS]
    weights = {}
    if args.arch == "independent":
        for (l, d) in pairs:
            x = bf16_to_f32(np.asarray(h_pre[l]))          # [4096, 768] f32
            y = multihot(idx_pre[l + d])                    # [4096, 512]
            w1, w2 = fit_rrr(x, y, args.rank, args.lam)
            weights[f"l{l}_d{d}_w1"] = w1
            weights[f"l{l}_d{d}_w2"] = w2
    else:
        for l in range(N_LAYERS):
            ds = [d for d in HORIZONS if l + d < N_LAYERS]
            if not ds:
                continue
            x = bf16_to_f32(np.asarray(h_pre[l]))
            y = np.concatenate([multihot(idx_pre[l + d]) for d in ds], axis=1)
            w1, w2 = fit_rrr(x, y, args.rank, args.lam)
            weights[f"l{l}_trunk"] = w1
            for j, d in enumerate(ds):
                weights[f"l{l}_d{d}_head"] = w2[:, j * N_EXPERTS:(j + 1) * N_EXPERTS]
    fit_s = time.time() - t0
    log(f"[probe] fit done in {fit_s:.1f}s ({len(pairs)} (layer,horizon) pairs)")

    # ---- RAM accounting (fp16 storage) ----
    n_trunk = sum(1 for k in weights if k.endswith("_trunk") or k.endswith("_w1"))
    n_head = sum(1 for k in weights if k.endswith("_head") or k.endswith("_w2"))
    r = args.rank
    if args.arch == "independent":
        params = len(pairs) * (D_MODEL * r + r * N_EXPERTS)
    else:
        params = n_trunk * D_MODEL * r + n_head * r * N_EXPERTS
    ram_fp16 = params * 2
    ram_fp32 = params * 4
    log(f"[probe] params={params:,}  fp16={ram_fp16/2**20:.2f} MiB  fp32={ram_fp32/2**20:.2f} MiB"
        f"  (cap 4.00 MiB: {'FITS' if ram_fp16 <= 4*2**20 else 'OVER'})")

    # ---- held-out evaluation on decode ----
    ev = slice(args.eval_start, 4096)
    results = {"arch": args.arch, "rank": r, "lam": args.lam,
               "ram_fp16_mib": ram_fp16 / 2**20, "eval_window": [args.eval_start, 4096],
               "horizons": {}}
    pred_idx_all = np.full((N_LAYERS, 3, 4096, TOPK), -1, dtype=np.int16)
    pred_score_all = np.zeros((N_LAYERS, 3, 4096, TOPK), dtype=np.float32)

    for d in HORIZONS:
        rec10, prec10, rec5, prec5, rec20, prec20 = [], [], [], [], [], []
        pers_rec = []  # persistence baseline: predict IDX[l+d,t] == IDX[l,t]
        for l in range(N_LAYERS):
            if l + d >= N_LAYERS:
                continue
            x = bf16_to_f32(np.asarray(h_dec[l]))
            if args.arch == "independent":
                w1 = weights[f"l{l}_d{d}_w1"]
                w2 = weights[f"l{l}_d{d}_w2"]
            else:
                w1 = weights[f"l{l}_trunk"]
                w2 = weights[f"l{l}_d{d}_head"]
            scores = (x @ w1) @ w2                        # [4096, 512]
            p10 = topk_sets(scores, 10)
            true = idx_dec[l + d]
            pred_idx_all[l, d - 1] = p10.astype(np.int16)
            pred_score_all[l, d - 1] = np.take_along_axis(
                scores, p10, axis=1).astype(np.float32)
            sl = slice(args.eval_start, 4096)
            rec10.append(recall_at(p10[sl], true[sl], 10))
            prec10.append(precision_at(p10[sl], true[sl], 10))
            p5 = p10[:, :5]
            rec5.append(recall_at(p5[sl], true[sl], 5))
            prec5.append(precision_at(p5[sl], true[sl], 5))
            p20 = topk_sets(scores, 20)
            rec20.append(recall_at(p20[sl], true[sl], 20))
            prec20.append(precision_at(p20[sl], true[sl], 20))
            pers_rec.append(recall_at(idx_dec[l][sl], true[sl], 10))
        m = lambda v: float(np.mean(v))
        results["horizons"][f"L+{d}"] = {
            "n_layers": len(rec10),
            "recall@10": m(rec10), "precision@10": m(prec10),
            "recall@5": m(rec5), "precision@5": m(prec5),
            "recall@20": m(rec20), "precision@20": m(prec20),
            "persistence_recall@10": m(pers_rec),
        }
        log(f"[probe] L+{d}: recall@10={m(rec10)*100:.1f}% prec@10={m(prec10)*100:.1f}% "
            f"rec@5={m(rec5)*100:.1f}% rec@20={m(rec20)*100:.1f}% "
            f"(persistence rec@10={m(pers_rec)*100:.1f}%)")

    results["fit_seconds"] = fit_s
    log(f"[probe] total {time.time()-t0:.1f}s")

    if args.out and not args.skip_export:
        pred_idx_all.tofile(args.out + "_pred_idx.bin")
        pred_score_all.tofile(args.out + "_pred_score.bin")
        np.savez(args.out + "_weights.npz", **weights)
        with open(args.out + "_metrics.json", "w") as f:
            json.dump(results, f, indent=2)
        log(f"[probe] exported -> {args.out}_pred_idx.bin / _pred_score.bin / _weights.npz / _metrics.json")
    else:
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
