#!/usr/bin/env python3
"""train the topic-horizon eviction head on captured 28L traces (numpy only).

head (one shared trunk, layer-conditioned output):

    x[t,l]   = [ h_lat[t,l] (768, bf16-rounded engine latent)
                 slow EMA of h_lat[:,l] (768, causal, half-life HL_EMA tok) ]
    z        = relu(W1 x + b1)                       # 1536 -> 128
    logit[l,e] = z . W2[e] + b2[l,e]                 # shared expert basis
    phat[l,e] = sigmoid(logit)                       # P(expert used in [t+LO .. t+HI])

targets: y[l,e] = 1 iff expert e at layer l is used at least once by the
router in tokens [t+17, t+256] of the same document (labels are truncated at
the document end and those rows are masked out, never imputed).

strict causality: features come from tokens <= t, labels from tokens t+17..t+256
of the TRAIN split only. val/test documents are never seen at train time.

quantization: int8 symmetric per-row (W1) / per-expert-row (W2) weights with
float32 scales, int8 per-sample inputs and per-sample hidden activations,
int32 accumulators (the exact form runtime/topic_horizon.cc executes).

usage:
  python tests/topic_horizon_train.py train --split train --val-split val
  python tests/topic_horizon_train.py eval --split test
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

KL = 28
KE = 512
KK = 10
KDIM = 768
HID = 64            # trunk width (int8 CPU cost is linear in it)
LO = 17
HI = 256
EMA_HL = 48.0
EARLY_BAND = 6          # L00..L05 get EARLY_W loss weight (the starved band)
EARLY_W = 2.0


def bf16_to_f32(u: np.ndarray) -> np.ndarray:
    return (u.astype(np.uint32) << 16).view(np.float32)


def load_split(taps: Path, manifest: Path, split: str) -> list[dict]:
    docs = [d for d in json.loads(manifest.read_text())["docs"] if d["split"] == split]
    out = []
    for d in docs:
        p = taps / split / f"{d['id']}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        h = bf16_to_f32(z["h_bf16"]).astype(np.float32)     # [M,28,768]
        out.append({
            "id": d["id"],
            "phase": str(z["phase"]),
            "h": h,
            "router": z["router"].astype(np.int32),          # [M,28,topk]
        })
    return out


def build_features(h: np.ndarray, alpha: float = None) -> np.ndarray:
    """[M,28,768] -> [M,28,1536] causal (h, slow EMA of h) per layer."""
    if alpha is None:
        alpha = 1.0 - 0.5 ** (1.0 / EMA_HL)
    M = h.shape[0]
    ema = np.empty_like(h)
    s = np.zeros((KL, KDIM), dtype=np.float32)
    for t in range(M):
        s = (1.0 - alpha) * s + alpha * h[t]
        ema[t] = s
    return np.concatenate([h, ema], axis=2)


def build_labels(router: np.ndarray, lo: int = LO, hi: int = HI,
                 soft_gamma: float = 0.0, exclude_recent: int = 0):
    """occupancy in [t+lo, t+hi] -> y [M,28,512], valid mask [M].

    soft_gamma == 0 gives the discrete any-use label (the #984 spec: 1 iff the
    router uses (l,e) anywhere in the window). soft_gamma in (0,1) instead
    gives the discounted occupancy min(1, sum_k gamma^(k-lo) * used[k]), which
    ranks "used at t+17" above "used only at t+200".
    """
    M = router.shape[0]
    occb = np.zeros((M, KL, KE), dtype=np.float64)
    ti = np.arange(M)[:, None]
    li = np.arange(KL)[None, :]
    for k in range(router.shape[2]):
        occb[ti, li, router[:, :, k]] = 1.0
    # exclude_recent > 0 gives the "starved" label: occupancy of the window
    # restricted to experts the cache has NOT seen in [t-exclude_recent, t-1],
    # i.e. the cold-but-returning experts that #979 measured as 54% of the
    # false evictions. It keeps the head off the same signal recency already has.
    ric = max(0, int(exclude_recent))
    if soft_gamma > 0:
        occ = occb * (soft_gamma ** np.arange(M, dtype=np.float64))[:, None, None]
    else:
        occ = occb
    cum = np.zeros((M + 1, KL, KE), dtype=np.float64)
    np.cumsum(occ, axis=0, out=cum[1:])
    cr = None
    if ric > 0:
        cr = np.zeros((M + 1, KL, KE), dtype=np.float64)
        np.cumsum(occb, axis=0, out=cr[1:])
    y = np.zeros((M, KL, KE), dtype=np.float32 if soft_gamma > 0 else np.uint8)
    valid = np.zeros(M, dtype=np.uint8)
    for t in range(M):
        t0 = min(t + lo, M)
        t1 = min(t + hi + 1, M)
        if t1 <= t0:
            continue
        w = cum[t1] - cum[t0]
        if ric > 0:
            r0 = max(0, t - ric)
            w = np.where((cr[t] - cr[r0]) > 0, 0.0, w)
        if soft_gamma > 0:
            y[t] = np.minimum(1.0, w / (soft_gamma ** (t + lo))).astype(np.float32)
        else:
            y[t] = w > 0
        # full window observed, and (starved label only) the recent mask too
        valid[t] = 1 if ((t + hi) < M and t >= ric) else 0
    return y, valid


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


class Head:
    def __init__(self, seed: int = 0, hid: int = HID):
        rng = np.random.default_rng(seed)
        self.W1 = (rng.standard_normal((hid, 2 * KDIM)) * (1.0 / np.sqrt(2 * KDIM))).astype(np.float32)
        self.b1 = np.zeros(hid, dtype=np.float32)
        self.W2 = (rng.standard_normal((KE, hid)) * (1.0 / np.sqrt(hid))).astype(np.float32)
        self.b2 = np.zeros((KL, KE), dtype=np.float32)
        self.params = ["W1", "b1", "W2", "b2"]
        self.m = {p: np.zeros_like(getattr(self, p)) for p in self.params}
        self.v = {p: np.zeros_like(getattr(self, p)) for p in self.params}
        self.t = 0

    def forward(self, x):                       # x [B,1536] -> [B,512]
        z = np.maximum(x @ self.W1.T + self.b1, 0.0)
        return z, z @ self.W2.T

    def step(self, x, y, layer, lr, wd=1e-5, wgt=None):
        B = x.shape[0]
        z_pre = x @ self.W1.T + self.b1
        z = np.maximum(z_pre, 0.0)
        logits = z @ self.W2.T + self.b2[layer]
        p = sigmoid(logits)
        if wgt is None:
            wgt = np.ones(B, dtype=np.float32)
        g = (p - y) * wgt[:, None] / B            # [B,512]
        gW2 = g.T @ z                             # [512,128]
        gb2 = np.zeros_like(self.b2)
        np.add.at(gb2, layer, g)
        gz = g @ self.W2                          # [B,128]
        gz[z <= 0.0] = 0.0
        gW1 = gz.T @ x                            # [128,1536]
        gb1 = gz.sum(0)
        grads = {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2}
        self.t += 1
        b1p, b2p = 0.9, 0.999
        for k in self.params:
            gr = grads[k]
            if k in ("W1", "W2"):
                gr = gr + wd * getattr(self, k)
            self.m[k] = b1p * self.m[k] + (1 - b1p) * gr
            self.v[k] = b2p * self.v[k] + (1 - b2p) * gr * gr
            mh = self.m[k] / (1 - b1p ** self.t)
            vh = self.v[k] / (1 - b2p ** self.t)
            getattr(self, k)[...] -= (lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)
        return float(-(y * np.log(p + 1e-7) + (1 - y) * np.log(1 - p + 1e-7)).mean())


def auroc_rows(scores: np.ndarray, labels: np.ndarray) -> float:
    """mean per-row AUROC over rows with both classes present."""
    n = scores.shape[1]
    order = np.argsort(scores, axis=1, kind="stable")
    ranks = np.empty_like(order, dtype=np.float64)
    np.put_along_axis(ranks, order, np.arange(1, n + 1, dtype=np.float64)[None, :].repeat(scores.shape[0], 0), axis=1)
    npos = labels.sum(1)
    ok = (npos > 0) & (npos < n)
    if not ok.any():
        return float("nan")
    npos_f = npos[ok].astype(np.float64)
    nneg_f = n - npos_f
    s = (ranks * labels).sum(1)[ok]
    auc = (s - npos_f * (npos_f + 1) / 2.0) / (npos_f * nneg_f)
    return float(auc.mean())


def iter_batches(feats, labels, valid_masks, rng, rows_per_pair=128, pool_reps=4):
    """yield (x [B,1536], y [B,512], layer [B], wgt [B]) over all (t,l) pairs."""
    pool = [(di, l) for di in range(len(feats)) for l in range(KL)] * pool_reps
    idx = rng.permutation(len(pool))
    per_pair = rows_per_pair
    for i0 in range(0, len(pool), per_pair):
        xs, ys, ls, ws = [], [], [], []
        for j in idx[i0 : i0 + per_pair]:
            di, l = pool[j]
            sel = np.nonzero(valid_masks[di])[0]
            if sel.size == 0:
                continue
            take = min(per_pair, sel.size)
            pick = rng.choice(sel, size=take, replace=False)
            xs.append(feats[di][pick, l, :])
            ys.append(labels[di][pick, l, :])
            ls.append(np.full(take, l, dtype=np.int32))
            ws.append(np.full(take, EARLY_W if l < EARLY_BAND else 1.0, dtype=np.float32))
        if not xs:
            continue
        yield (np.concatenate(xs), np.concatenate(ys).astype(np.float32),
               np.concatenate(ls), np.concatenate(ws))


def make_dataset(taps: Path, manifest: Path, split: str, lo: int = LO, hi: int = HI,
                 soft_gamma: float = 0.0, exclude_recent: int = 0):
    docs = load_split(taps, manifest, split)
    feats, labels, valid_masks, meta = [], [], [], []
    for d in docs:
        f = build_features(d["h"])
        y, v = build_labels(d["router"], lo, hi, soft_gamma, exclude_recent)
        feats.append(f)
        labels.append(y)
        valid_masks.append(v)
        meta.append((d["id"], d["phase"], f.shape[0]))
    return feats, labels, valid_masks, meta, docs


def train_main(args) -> int:
    t0 = time.time()
    feats, labels, valid, meta, docs = make_dataset(args.taps, args.manifest,
                                                    args.split, args.lo, args.hi,
                                                    args.soft_gamma,
                                                    args.exclude_recent)
    n_tok = sum(m[2] for m in meta)
    print(f"train split: {len(meta)} docs, {n_tok} tokens, "
          f"{sum(int(v.sum()) for v in valid)*KL} masked-in (t,l) rows "
          f"({time.time()-t0:.1f}s load)", flush=True)

    vfeats, vlabels, vvalid, vmeta, _ = make_dataset(args.taps, args.manifest,
                                                     args.val_split, args.lo, args.hi,
                                                     args.soft_gamma)
    print(f"val split: {len(vmeta)} docs, {sum(m[2] for m in vmeta)} tokens", flush=True)

    head = Head(seed=args.seed, hid=args.hid)
    rng = np.random.default_rng(args.seed + 1)
    best = -1.0
    best_state = {p: getattr(head, p).copy() for p in head.params}
    for ep in range(args.epochs):
        tot, nb = 0.0, 0
        for x, y, layer, w in iter_batches(feats, labels, valid, rng,
                                           args.rows_per_pair, args.pool_reps):
            tot += head.step(x, y, layer, args.lr, wgt=w)
            nb += 1
        # val AUROC (subsample tokens for speed)
        aucs = []
        for i in range(len(vfeats)):
            sel = np.nonzero(vvalid[i])[0][:: args.val_stride]
            for l in range(0, KL, 4):
                _, logits = head.forward(vfeats[i][sel, l, :])
                aucs.append(auroc_rows(logits, vlabels[i][sel, l, :]))
        auc = float(np.nanmean(aucs))
        print(f"epoch {ep}: loss={tot/max(nb,1):.5f} valAUROC(4l)={auc:.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)
        if auc > best:
            best = auc
            best_state = {p: getattr(head, p).copy() for p in head.params}
    for p, v in best_state.items():
        setattr(head, p, v)
    save_head(head, args.out, args)
    print(f"saved {args.out} (best val AUROC {best:.4f})", flush=True)
    return 0


def quantize(head: Head) -> dict:
    """int8 symmetric quantization exactly as runtime/topic_horizon.cc runs it."""
    q = {}
    s1 = np.abs(head.W1).max(axis=1) / 127.0
    s1[s1 == 0] = 1e-8
    q["W1_i8"] = np.clip(np.round(head.W1 / s1[:, None]), -127, 127).astype(np.int8)
    q["s1"] = s1.astype(np.float32)
    s2 = np.abs(head.W2).max(axis=1) / 127.0
    s2[s2 == 0] = 1e-8
    q["W2_i8"] = np.clip(np.round(head.W2 / s2[:, None]), -127, 127).astype(np.int8)
    q["s2"] = s2.astype(np.float32)
    q["b1"] = head.b1.astype(np.float32)
    q["b2"] = head.b2.astype(np.float32)
    return q


def run_int8(q, x, layer):
    """int8 path: per-sample input scale, int8 hidden, int32 accumulators."""
    sx = np.abs(x).max(axis=1, keepdims=True) / 127.0
    sx[sx == 0] = 1e-8
    xi = np.clip(np.round(x / sx), -127, 127).astype(np.int32)
    acc1 = xi @ q["W1_i8"].astype(np.int32).T          # int32
    z = acc1.astype(np.float32) * (sx * q["s1"][None, :]) + q["b1"][None, :]
    z = np.maximum(z, 0.0)
    sz = np.abs(z).max(axis=1, keepdims=True) / 127.0
    sz[sz == 0] = 1e-8
    zi = np.clip(np.round(z / sz), -127, 127).astype(np.int32)
    acc2 = zi @ q["W2_i8"].astype(np.int32).T
    return acc2.astype(np.float32) * (sz * q["s2"][None, :]) + q["b2"][layer]


def save_head(head: Head, out: Path, args) -> None:
    q = quantize(head)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **q)
    blob = out.with_suffix(".bin")
    hid = head.W1.shape[0]
    with blob.open("wb") as f:
        f.write(b"THHD0001")
        np.array([hid, 2 * KDIM, KE, KL, args.lo, args.hi], dtype=np.int32).tofile(f)
        q["W1_i8"].tofile(f)
        q["s1"].tofile(f)
        q["b1"].tofile(f)
        q["W2_i8"].tofile(f)
        q["s2"].tofile(f)
        q["b2"].tofile(f)
    nbytes = (blob.stat().st_size - 8 - 6 * 4
              + 2 * KL * KDIM * 4          # slow EMA + last-latent state
              + KL * KE * 4                # score buffer (float)
              + 4096 * 4                   # sigmoid table
              + (2 * KDIM + 2 * HID) * 4)  # input/hidden scratch
    meta = {
        "hid": head.W1.shape[0], "in_dim": 2 * KDIM, "n_experts": KE, "n_layers": KL,
        "horizon_lo": args.lo, "horizon_hi": args.hi,
        "exclude_recent": args.exclude_recent,
        "soft_gamma": args.soft_gamma, "ema_half_life_tok": EMA_HL,
        "early_band": EARLY_BAND, "early_weight": EARLY_W,
        "blob_bytes": int(blob.stat().st_size),
        "blob_sha256": hashlib.sha256(blob.read_bytes()).hexdigest(),
        "runtime_ram_bytes": int(nbytes),
        "slots_charged": int(-(-nbytes // int(2.8222 * 1024 * 1024))),
        "mean_slab_mib": 2.8222,
        "trained_from": str(args.taps), "train_split": args.split,
        "epochs": args.epochs, "lr": args.lr, "seed": args.seed,
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(f"int8 blob {blob} {blob.stat().st_size} B; runtime RAM {nbytes} B "
          f"= {nbytes/1048576:.3f} MiB -> charges {meta['slots_charged']} slot(s)", flush=True)


def eval_main(args) -> int:
    head = load_head(args.out)
    q = quantize(head)
    feats, labels, valid, meta, docs = make_dataset(args.taps, args.manifest,
                                                    args.split, args.lo, args.hi,
                                                    args.soft_gamma,
                                                    args.exclude_recent)
    print(f"{args.split} split: {len(meta)} docs, {sum(m[2] for m in meta)} tokens", flush=True)
    per_phase, per_layer = {}, {}
    auc_f32_all, auc_i8_all, auc_cur_all, auc_freq_all = [], [], [], []
    for i in range(len(feats)):
        sel = np.nonzero(valid[i])[0]
        if sel.size == 0:
            continue
        phase = meta[i][1]
        for l in range(KL):
            x = feats[i][sel, l, :]
            y = labels[i][sel, l, :]
            _, lg32 = head.forward(x)
            lg8 = run_int8(q, x, l)
            # trivial baselines computed causally from the router ids
            used_now = np.zeros((sel.size, KE), dtype=np.float32)
            r = docs[i]["router"]
            for k in range(r.shape[2]):
                used_now[np.arange(sel.size), r[sel, l, k]] = 1.0
            freq = np.zeros((sel.size, KE), dtype=np.float32)
            for back in range(1, 65):
                src = np.clip(sel - back, 0, r.shape[0] - 1)
                for k in range(r.shape[2]):
                    freq[np.arange(sel.size), r[src, l, k]] += 1.0
            a32 = auroc_rows(lg32, y)
            a8 = auroc_rows(lg8, y)
            ac = auroc_rows(used_now, y)
            af = auroc_rows(freq, y)
            if np.isfinite(a32):
                auc_f32_all.append(a32)
                auc_i8_all.append(a8)
                auc_cur_all.append(ac)
                auc_freq_all.append(af)
                per_phase.setdefault(phase, []).append(a8)
                per_layer.setdefault(l, []).append(a8)
    print(f"[{args.split}] mean per-(t,l) AUROC over 512 experts, "
          f"label = used in [{args.lo}..{args.hi}] tok:", flush=True)
    print(f"  head fp32      {np.mean(auc_f32_all):.4f}", flush=True)
    print(f"  head int8      {np.mean(auc_i8_all):.4f}", flush=True)
    print(f"  used-now probe {np.mean(auc_cur_all):.4f}", flush=True)
    print(f"  freq-64 probe  {np.mean(auc_freq_all):.4f}", flush=True)
    for ph, v in per_phase.items():
        print(f"  phase {ph:9s} int8 AUROC {np.mean(v):.4f} (n={len(v)})", flush=True)
    print("  per-layer int8 AUROC:", flush=True)
    print("   " + " ".join(f"L{l:02d}:{np.mean(v):.3f}" for l, v in sorted(per_layer.items())), flush=True)
    return 0


def trace_eval_main(args) -> int:
    """AUROC on the exact replay trace: the same (idx, H_28L, RLS pred cache)
    the bench consumes, so the head and the baseline signal are compared on
    identical rows. label = used in [t+lo .. t+hi] of the trace itself."""
    idx = np.fromfile(args.bin_dir / f"idx_28l_{args.trace}.bin", dtype=np.int16)
    idx = idx.reshape(KL, 4096, KK)
    router = np.transpose(idx, (1, 0, 2)).astype(np.int32)      # [T,28,10]
    h16 = np.load(args.h_dir / f"H_28L_{args.trace}.npy")
    h = bf16_to_f32(np.asarray(h16)).astype(np.float32)         # [28,4096,768]
    h = np.transpose(h, (1, 0, 2))                              # [4096,28,768]
    y, valid = build_labels(router, args.lo, args.hi, args.soft_gamma,
                            args.exclude_recent)
    sel = np.nonzero(valid)[0]
    print(f"trace {args.trace}: {h.shape[0]} tokens, {sel.size} with a full "
          f"[{args.lo}..{args.hi}] window", flush=True)

    head = load_head(args.out)
    q = quantize(head)
    feats = build_features(h)
    rows = []
    for l in range(KL):
        x = feats[sel, l, :]
        _, lg32 = head.forward(x)
        lg8 = run_int8(q, x, l)
        rows.append((l, auroc_rows(lg32, y[sel, l, :]), auroc_rows(lg8, y[sel, l, :])))
    print(f"  head fp32 AUROC {np.mean([r[1] for r in rows]):.4f} | "
          f"head int8 {np.mean([r[2] for r in rows]):.4f}", flush=True)

    # history-only probe: per-(t,l) frequency of each expert over the last 64
    # tokens (what the dual EMA roughly captures, no latent access at all)
    auc_freq = []
    for l in range(KL):
        f = np.zeros((sel.size, KE), dtype=np.float32)
        for back in range(1, 65):
            src = np.clip(sel - back, 0, router.shape[0] - 1)
            for k in range(KK):
                f[np.arange(sel.size), router[src, l, k]] += 1.0
        auc_freq.append(auroc_rows(f, y[sel, l, :]))
    print(f"  freq-64 probe AUROC {np.mean(auc_freq):.4f}", flush=True)

    pred_path = args.bin_dir / f"pred_{args.trace}_{args.pred_kind}.f32"
    if pred_path.exists():
        pred = np.fromfile(pred_path, dtype=np.float32).reshape(4096, KL, KE)
        auc_rls = [auroc_rows(pred[sel, l, :], y[sel, l, :]) for l in range(KL)]
        print(f"  RLS hazard ({args.pred_kind}) AUROC {np.mean(auc_rls):.4f}", flush=True)
        for l, a32, a8 in rows[:6]:
            print(f"    L{l:02d}: head-int8 {a8:.4f} rls {auc_rls[l]:.4f} "
                  f"freq64 {auc_freq[l]:.4f}", flush=True)
    else:
        print(f"  [warn] no pred cache at {pred_path}", flush=True)
    return 0


def load_head(path: Path) -> Head:
    z = np.load(path)
    head = Head(seed=0, hid=z["W1_i8"].shape[0])
    head.W1 = z["W1_i8"].astype(np.float32) * z["s1"][:, None]
    head.b1 = z["b1"]
    head.W2 = z["W2_i8"].astype(np.float32) * z["s2"][:, None]
    head.b2 = z["b2"]
    return head


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("train", "eval", "trace-eval"):
        p = sub.add_parser(name)
        p.add_argument("--taps", type=Path, default=Path("results/topic_horizon/taps"))
        p.add_argument("--manifest", type=Path, default=Path("results/topic_horizon/manifest.json"))
        p.add_argument("--split", default="train" if name == "train" else "test")
        p.add_argument("--out", type=Path, default=Path("results/topic_horizon/head.npz"))
        p.add_argument("--lo", type=int, default=LO, help="window start offset (tok)")
        p.add_argument("--hi", type=int, default=HI, help="window end offset (tok)")
        p.add_argument("--exclude-recent", type=int, default=0,
                       help="starved label: ignore experts used in [t-K, t-1]")
        p.add_argument("--soft-gamma", type=float, default=0.0,
                       help="0 = discrete any-use label; 0<g<1 = discounted occupancy")
    tr = sub.choices["train"]
    tr.add_argument("--val-split", default="val")
    tr.add_argument("--epochs", type=int, default=12)
    tr.add_argument("--rows-per-pair", type=int, default=32)
    tr.add_argument("--pool-reps", type=int, default=8)
    tr.add_argument("--lr", type=float, default=2e-3)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--hid", type=int, default=HID)
    tr.add_argument("--val-stride", type=int, default=8)
    te = sub.choices["trace-eval"]
    te.add_argument("--bin-dir", type=Path, default=Path("/tmp/th_replay"))
    te.add_argument("--h-dir", type=Path, default=Path("results/topic_horizon/h"))
    te.add_argument("--trace", default="th_test")
    te.add_argument("--pred-kind", default="flat", choices=("flat", "prog"))
    args = ap.parse_args()
    if args.cmd == "train":
        return train_main(args)
    if args.cmd == "eval":
        return eval_main(args)
    return trace_eval_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
