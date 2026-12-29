#!/usr/bin/env python3
"""Offline CPU-only cache replay on real NCTRACE2 v7 traces.

Replays the 50k-token OOS test split of `/home/q/Development/Scratch/trace_v7_scaled`
through:
  - exact LRU at the configured slot budget (current online baseline proxy)
  - exact Belady MIN oracle (offline optimal, uniform-slot capacity)
  - optional exact V5DualEmaRls scorer (dual-EMA + burst guard + 3-band
    Lagrange, RLS hazard term disabled because hidden-state RLS predictions
    are not materialized in this fast Python replay)

The trace reader skips the hidden-state block and only reads expert IDs,
flags, domain IDs and token IDs, keeping peak RSS well under 1.5 GiB.

Usage:
  HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 \
    /home/q/Downloads/bin/python3.14 scripts/sim_belady_v7.py \
      --trace-dir /home/q/Development/Scratch/trace_v7_scaled \
      --split test --slots 3392 --capacity-gib 10.055 \
      --json-out results/sim_belady_v7.json
"""

from __future__ import annotations

import argparse
import collections
import heapq
import json
import math
import os
import struct
import sys
import time
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

os.environ.setdefault("HIP_VISIBLE_DEVICES", "")
os.environ.setdefault("ROCR_VISIBLE_DEVICES", "")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

SHARD_MAGIC = b"NCTRACE2"
SHARD_HEADER_BYTES = 128
H_DTYPE_FP8_SCALED = 0
H_DTYPE_BF16 = 1
N_MOE_LAYERS = 28
N_EXPERTS = 512
TOPK = 10
N_ITEMS = N_MOE_LAYERS * N_EXPERTS


def _parse_header(raw: bytes) -> Dict[str, int]:
    if len(raw) < SHARD_HEADER_BYTES:
        raise ValueError(f"truncated shard header: {len(raw)}")
    if raw[:8] != SHARD_MAGIC:
        raise ValueError(f"bad shard magic: {raw[:8]!r}")
    (
        _magic,
        version,
        n_tokens,
        h_dim,
        h_dtype,
        h_stride,
        n_h_rows,
        n_moe_layers,
        topk,
        split_id,
        shard_idx,
        payload_bytes,
        payload_crc32,
        header_crc32,
    ) = struct.unpack("<8s10IQII", raw[:64])
    calc_hcrc = zlib.crc32(raw[:60]) & 0xFFFFFFFF
    if calc_hcrc != header_crc32:
        raise ValueError(
            f"header crc32 mismatch: got {header_crc32:#x}, expected {calc_hcrc:#x}"
        )
    if version != 1:
        raise ValueError(f"unsupported shard version {version}")
    return {
        "version": version,
        "n_tokens": n_tokens,
        "h_dim": h_dim,
        "h_dtype": h_dtype,
        "h_stride": h_stride,
        "n_h_rows": n_h_rows,
        "n_moe_layers": n_moe_layers,
        "topk": topk,
        "split_id": split_id,
        "shard_idx": shard_idx,
        "payload_bytes": payload_bytes,
        "payload_crc32": payload_crc32,
    }


def _h_block_bytes(hdr: Dict[str, int]) -> int:
    if hdr["h_dtype"] == H_DTYPE_FP8_SCALED:
        return hdr["n_h_rows"] * hdr["h_dim"] + hdr["n_h_rows"] * 2
    if hdr["h_dtype"] == H_DTYPE_BF16:
        return hdr["n_h_rows"] * hdr["h_dim"] * 2
    raise ValueError(f"unknown h_dtype={hdr['h_dtype']}")


def read_shard_experts(path: Path, verify_payload: bool = False) -> Tuple[Dict[str, int], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reads only expert_ids/flags/domain_ids/token_ids from one NCTRACE2 shard."""
    with path.open("rb") as f:
        raw_hdr = f.read(SHARD_HEADER_BYTES)
        hdr = _parse_header(raw_hdr)
        h_bytes = _h_block_bytes(hdr)
        e_len = hdr["n_tokens"] * hdr["n_moe_layers"] * hdr["topk"] * 2
        f.seek(SHARD_HEADER_BYTES + h_bytes)
        expert_raw = f.read(e_len)
        flags_raw = f.read(hdr["n_tokens"])
        domain_raw = f.read(hdr["n_tokens"])
        token_raw = f.read(hdr["n_tokens"] * 4)
        if verify_payload:
            # Verify the full payload CRC without keeping it in RAM.
            f.seek(SHARD_HEADER_BYTES)
            crc = 0
            remaining = hdr["payload_bytes"]
            while remaining > 0:
                chunk = f.read(min(1 << 20, remaining))
                if not chunk:
                    raise ValueError(f"truncated payload in {path}")
                crc = zlib.crc32(chunk, crc) & 0xFFFFFFFF
                remaining -= len(chunk)
            if crc != hdr["payload_crc32"]:
                raise ValueError(
                    f"payload crc32 mismatch in {path}: {crc:#x} != {hdr['payload_crc32']:#x}"
                )
    expert_ids = np.frombuffer(expert_raw, dtype=np.uint16).reshape(
        hdr["n_tokens"], hdr["n_moe_layers"], hdr["topk"]
    ).copy()
    flags = np.frombuffer(flags_raw, dtype=np.uint8).copy()
    domain_ids = np.frombuffer(domain_raw, dtype=np.uint8).copy()
    token_ids = np.frombuffer(token_raw, dtype=np.uint32).copy()
    return hdr, expert_ids, flags, domain_ids, token_ids


def discover_split_shards(trace_dir: Path, split: str) -> List[Path]:
    manifest_p = trace_dir / "manifest.json"
    if manifest_p.is_file():
        man = json.loads(manifest_p.read_text(encoding="utf-8"))
        paths = []
        for entry in man.get("shards", []):
            if str(entry.get("split")) == split:
                p = trace_dir / str(entry["file"])
                if p.is_file():
                    paths.append(p)
        if paths:
            return sorted(paths, key=lambda p: p.name)
    # Fallback: scan headers.
    split_id = {"train": 0, "val": 1, "test": 2}[split]
    paths = []
    for p in sorted(trace_dir.glob("*.nctrace2")):
        with p.open("rb") as f:
            hdr = _parse_header(f.read(SHARD_HEADER_BYTES))
        if hdr["split_id"] == split_id:
            paths.append(p)
    return paths


def load_split_requests(
    trace_dir: Path,
    split: str,
    *,
    max_tokens: int = 0,
    verify_payload: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Returns (req_item_ids int32, token_of_req int32, domain_of_token uint8, n_tokens)."""
    shards = discover_split_shards(trace_dir, split)
    if not shards:
        raise FileNotFoundError(f"no {split} shards found in {trace_dir}")
    req_parts: List[np.ndarray] = []
    tok_parts: List[np.ndarray] = []
    dom_parts: List[np.ndarray] = []
    tok_base = 0
    for p in shards:
        hdr, expert_ids, _flags, domain_ids, _token_ids = read_shard_experts(
            p, verify_payload=verify_payload
        )
        n_tok = int(hdr["n_tokens"])
        if max_tokens > 0 and tok_base + n_tok > max_tokens:
            n_tok = max_tokens - tok_base
            if n_tok <= 0:
                break
            expert_ids = expert_ids[:n_tok]
            domain_ids = domain_ids[:n_tok]
        # Token-major, layer-major, topk-minor flat request stream.
        layer_ids = np.arange(N_MOE_LAYERS, dtype=np.int32)[None, :, None] * N_EXPERTS
        flat = (layer_ids + expert_ids.astype(np.int32)).reshape(-1)
        req_parts.append(flat)
        tok_parts.append(
            np.repeat(np.arange(tok_base, tok_base + n_tok, dtype=np.int32), N_MOE_LAYERS * TOPK)
        )
        dom_parts.append(domain_ids.astype(np.uint8))
        tok_base += n_tok
        if max_tokens > 0 and tok_base >= max_tokens:
            break
    req = np.concatenate(req_parts).astype(np.int32, copy=False)
    tok_of_req = np.concatenate(tok_parts).astype(np.int32, copy=False)
    domain_of_token = np.concatenate(dom_parts).astype(np.uint8, copy=False)
    return req, tok_of_req, domain_of_token, tok_base


def simulate_lru(req: np.ndarray, slots: int) -> np.ndarray:
    """Exact LRU; returns uint8 miss flags per request."""
    n = int(req.size)
    miss = np.empty(n, dtype=np.uint8)
    od: "collections.OrderedDict[int, None]" = collections.OrderedDict()
    req_list = req.tolist()
    for i, x in enumerate(req_list):
        if x in od:
            od.move_to_end(x)
            miss[i] = 0
        else:
            miss[i] = 1
            if len(od) >= slots:
                od.popitem(last=False)
            od[x] = None
    return miss


def compute_next_use(req: np.ndarray) -> np.ndarray:
    """next_use[i] = next request index > i with same item, else INF."""
    n = int(req.size)
    inf = n + 1
    next_use = np.full(n, inf, dtype=np.int32)
    order = np.argsort(req, kind="stable")
    sorted_req = req[order]
    same = sorted_req[:-1] == sorted_req[1:]
    if np.any(same):
        src = order[:-1][same]
        dst = order[1:][same]
        next_use[src] = dst.astype(np.int32)
    return next_use


def simulate_belady(req: np.ndarray, slots: int, next_use: Optional[np.ndarray] = None) -> np.ndarray:
    """Exact Belady MIN oracle (uniform slots); returns uint8 miss flags."""
    n = int(req.size)
    if next_use is None:
        next_use = compute_next_use(req)
    inf = n + 1
    max_next = n + 2
    item_bits = 14  # 2^14 = 16384 > 14336
    item_mask = (1 << item_bits) - 1
    resident = bytearray(N_ITEMS)
    cur_next = np.full(N_ITEMS, inf, dtype=np.int32)
    heap: List[int] = []
    count = 0
    misses = 0
    miss = np.empty(n, dtype=np.uint8)
    req_list = req.tolist()
    next_list = next_use.tolist()
    heappush = heapq.heappush
    heappop = heapq.heappop
    heapify = heapq.heapify
    rebuild_thresh = max(4 * slots, 1024)
    for i in range(n):
        x = req_list[i]
        nu = next_list[i]
        if resident[x]:
            miss[i] = 0
            cur_next[x] = nu
            heappush(heap, ((max_next - nu) << item_bits) | x)
        else:
            miss[i] = 1
            misses += 1
            if count >= slots:
                while True:
                    key = heappop(heap)
                    v = key & item_mask
                    v_nu = max_next - (key >> item_bits)
                    if resident[v] and int(cur_next[v]) == v_nu:
                        resident[v] = 0
                        count -= 1
                        break
            resident[x] = 1
            count += 1
            cur_next[x] = nu
            heappush(heap, ((max_next - nu) << item_bits) | x)
        if len(heap) > rebuild_thresh:
            heap = [
                ((max_next - int(cur_next[v])) << item_bits) | v
                for v in range(N_ITEMS)
                if resident[v]
            ]
            heapify(heap)
    return miss


def simulate_dual_ema(
    req: np.ndarray,
    tok_of_req: np.ndarray,
    slots: int,
    *,
    burst_guard_reqs: int = 1120,
    half_life_fast: float = 4.0,
    half_life_slow: float = 24.0,
    alpha: float = 48.0,
    layer_mult_early: float = 1.15,
    layer_mult_band: int = 5,
    sz_beta: float = 1.0,
    w_slow: float = 1.0,
) -> np.ndarray:
    """Exact V5DualEmaRls scorer with the RLS hazard term disabled (p=0).

    Mirrors runtime/rls_cache.cc AccessEmaRls/ComputeItemScore for uniform
    item sizes: score = (e1 + w_slow*e2) * layer_mult / sz_mib^sz_beta.
    """
    n = int(req.size)
    inv_h = 1.0 / half_life_fast
    inv_h2 = 1.0 / half_life_slow
    layer_mult = np.ones(N_MOE_LAYERS, dtype=np.float64)
    layer_mult[:layer_mult_band] = layer_mult_early
    # Uniform slot size: the common 1/sz_mib^sz_beta factor cancels in ranking.
    item_layer = (np.arange(N_ITEMS, dtype=np.int32) // N_EXPERTS)
    item_mult = layer_mult[item_layer]

    log_s = np.full(N_ITEMS, -1.0e300, dtype=np.float64)
    log_s2 = np.full(N_ITEMS, -1.0e300, dtype=np.float64)
    last_req = np.full(N_ITEMS, -1, dtype=np.int64)
    ins_req = np.full(N_ITEMS, -1, dtype=np.int64)
    resident = bytearray(N_ITEMS)
    cscore = np.zeros(N_ITEMS, dtype=np.float64)
    version = np.zeros(N_ITEMS, dtype=np.int64)
    heap: List[Tuple[float, int, int]] = []
    count = 0
    dirty = True
    cur_tok = -1
    misses = 0
    miss = np.empty(n, dtype=np.uint8)
    req_list = req.tolist()
    tok_list = tok_of_req.tolist()
    heappush = heapq.heappush
    heappop = heapq.heappop
    heapify = heapq.heapify

    def logadd2(a: float, b: float) -> float:
        if a < b:
            a, b = b, a
        if b < -1.0e200:
            return a
        return a + math.log2(1.0 + 2.0 ** (b - a))

    def score_one(x: int, td: float) -> float:
        lx = int(item_layer[x])
        ls = log_s[x] - td * inv_h
        e1 = 2.0 ** ls if ls > -60.0 else 0.0
        ls2 = log_s2[x] - td * inv_h2
        e2 = 2.0 ** ls2 if ls2 > -60.0 else 0.0
        return (e1 + w_slow * e2) * item_mult[x]

    def rebuild_scores(td: float) -> None:
        nonlocal heap
        idx = np.flatnonzero(np.frombuffer(resident, dtype=np.uint8))
        if idx.size == 0:
            heap = []
            return
        ls = log_s[idx] - td * inv_h
        e1 = np.where(ls > -60.0, np.exp2(ls), 0.0)
        ls2 = log_s2[idx] - td * inv_h2
        e2 = np.where(ls2 > -60.0, np.exp2(ls2), 0.0)
        sc = (e1 + w_slow * e2) * item_mult[idx]
        cscore[idx] = sc
        version[idx] += 1
        heap = [(float(sc[j]), int(idx[j]), int(version[idx[j]])) for j in range(idx.size)]
        heapify(heap)

    def rebuild_heap_from_scores() -> None:
        nonlocal heap
        idx = np.flatnonzero(np.frombuffer(resident, dtype=np.uint8))
        heap = [(float(cscore[int(v)]), int(v), int(version[int(v)])) for v in idx]
        heapify(heap)

    for i in range(n):
        x = req_list[i]
        t = tok_list[i]
        if t != cur_tok:
            cur_tok = t
            dirty = True
        td = float(t)
        lx = int(item_layer[x])
        log_s[x] = logadd2(float(log_s[x]), td * inv_h)
        log_s2[x] = logadd2(float(log_s2[x]), td * inv_h2)
        last_req[x] = i
        if resident[x]:
            miss[i] = 0
            if not dirty:
                sc = score_one(x, td)
                cscore[x] = sc
                version[x] += 1
                heappush(heap, (sc, x, int(version[x])))
                if len(heap) > max(4 * slots, 1024):
                    rebuild_heap_from_scores()
            continue
        miss[i] = 1
        misses += 1
        if count >= slots:
            if dirty:
                rebuild_scores(td)
                dirty = False
            held: List[Tuple[float, int, int]] = []
            victim = -1
            while heap:
                sc_v, v, ver = heappop(heap)
                if not resident[v] or int(version[v]) != ver:
                    continue
                if burst_guard_reqs > 0 and (i - int(ins_req[v])) < burst_guard_reqs:
                    held.append((sc_v, v, ver))
                    continue
                victim = v
                break
            if victim < 0:
                # All residents guarded: evict lowest-score held item.
                if held:
                    held.sort(key=lambda z: z[0])
                    sc_v, victim, ver = held.pop(0)
                else:
                    # Should not happen when count >= slots; fall back to any resident.
                    victim = int(np.flatnonzero(np.frombuffer(resident, dtype=np.uint8))[0])
            for entry in held:
                heappush(heap, entry)
            resident[victim] = 0
            version[victim] += 1
            count -= 1
        resident[x] = 1
        count += 1
        ins_req[x] = i
        version[x] += 1
        if dirty:
            # C++ recomputes all resident scores on the first eviction-needing
            # miss; if we admitted without eviction, keep dirty state.
            pass
        else:
            sc = score_one(x, td)
            cscore[x] = sc
            heappush(heap, (sc, x, int(version[x])))
            if len(heap) > max(4 * slots, 1024):
                rebuild_heap_from_scores()
    return miss


def summarize(
    miss: np.ndarray,
    tok_of_req: np.ndarray,
    domain_of_token: np.ndarray,
    n_tokens: int,
    *,
    mean_slab_bytes: float,
) -> Dict[str, object]:
    n_reqs = int(miss.size)
    misses = int(miss.sum())
    miss_rate = misses / max(1, n_reqs)
    hit_rate = 1.0 - miss_rate
    miss_per_tok = misses / max(1, n_tokens)
    mib_per_tok = miss_per_tok * mean_slab_bytes / (1024.0 * 1024.0)
    # Per-domain breakdown (domain id is per token).
    per_domain: Dict[str, Dict[str, float]] = {}
    tok_misses = miss.reshape(n_tokens, N_MOE_LAYERS * TOPK).sum(axis=1)
    for d in sorted(int(v) for v in np.unique(domain_of_token)):
        mask = domain_of_token == d
        nt = int(mask.sum())
        if nt == 0:
            continue
        dm = int(tok_misses[mask].sum())
        dr = dm / max(1, nt * N_MOE_LAYERS * TOPK)
        per_domain[str(d)] = {
            "tokens": nt,
            "misses": dm,
            "miss_rate": dr,
            "hit_rate": 1.0 - dr,
            "miss_per_tok": dm / nt,
        }
    return {
        "n_requests": n_reqs,
        "misses": misses,
        "miss_rate": miss_rate,
        "hit_rate": hit_rate,
        "miss_per_tok": miss_per_tok,
        "mib_per_tok": mib_per_tok,
        "per_domain": per_domain,
    }


def _self_test() -> None:
    """Brute-force cross-check of LRU and Belady on a small random trace."""
    rng = np.random.default_rng(1234)
    n_items = 16
    n_reqs = 400
    slots = 5
    req = rng.integers(0, n_items, size=n_reqs, dtype=np.int32)
    # Brute-force LRU.
    lru_ref = np.zeros(n_reqs, dtype=np.uint8)
    cache: List[int] = []
    for i, x in enumerate(req.tolist()):
        if x in cache:
            cache.remove(x)
            cache.append(x)
        else:
            lru_ref[i] = 1
            if len(cache) >= slots:
                cache.pop(0)
            cache.append(x)
    lru_got = simulate_lru(req, slots)
    assert np.array_equal(lru_ref, lru_got), "LRU self-test mismatch"
    # Brute-force Belady.
    bel_ref = np.zeros(n_reqs, dtype=np.uint8)
    resident: List[int] = []
    for i, x in enumerate(req.tolist()):
        if x in resident:
            continue
        bel_ref[i] = 1
        if len(resident) >= slots:
            # Find resident item whose next use is farthest.
            best_j = -1
            best_next = -1
            for j, y in enumerate(resident):
                nxt = n_reqs + 1
                for k in range(i + 1, n_reqs):
                    if int(req[k]) == y:
                        nxt = k
                        break
                if nxt > best_next:
                    best_next = nxt
                    best_j = j
            resident.pop(best_j)
        resident.append(x)
    bel_got = simulate_belady(req, slots)
    assert np.array_equal(bel_ref, bel_got), "Belady self-test mismatch"
    print("[self-test] LRU and Belady brute-force cross-check PASS")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Offline Belady/LRU/dual-EMA cache replay on NCTRACE2 v7")
    ap.add_argument("--trace-dir", type=Path, default=Path("/home/q/Development/Scratch/trace_v7_scaled"))
    ap.add_argument("--split", choices=("train", "val", "test"), default="test")
    ap.add_argument("--slots", type=int, default=3392)
    ap.add_argument("--capacity-gib", type=float, default=10.055)
    ap.add_argument("--max-tokens", type=int, default=0)
    ap.add_argument("--policies", nargs="+", default=["lru", "belady", "dual_ema"],
                    choices=("lru", "belady", "dual_ema"))
    ap.add_argument("--burst-guard-reqs", type=int, default=1120)
    ap.add_argument("--verify-payload", action="store_true")
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        _self_test()
        return 0

    t0 = time.perf_counter()
    req, tok_of_req, domain_of_token, n_tokens = load_split_requests(
        args.trace_dir,
        args.split,
        max_tokens=args.max_tokens,
        verify_payload=args.verify_payload,
    )
    t_load = time.perf_counter() - t0
    n_reqs = int(req.size)
    capacity_bytes = args.capacity_gib * (1024.0 ** 3)
    slot_bytes = capacity_bytes / max(1, args.slots)
    mean_slab_bytes = 2958966.0  # v7 manifest mean_full_slab_bytes
    print(
        f"[sim_belady_v7] split={args.split} tokens={n_tokens} requests={n_reqs} "
        f"slots={args.slots} capacity={args.capacity_gib:.3f} GiB "
        f"slot_bytes={slot_bytes:.0f} load={t_load:.2f}s",
        flush=True,
    )

    results: Dict[str, object] = {
        "schema": "nc16.sim_belady_v7.v1",
        "trace_dir": str(args.trace_dir),
        "split": args.split,
        "n_tokens": n_tokens,
        "n_requests": n_reqs,
        "slots": args.slots,
        "capacity_gib": args.capacity_gib,
        "capacity_bytes": capacity_bytes,
        "slot_bytes": slot_bytes,
        "mean_slab_bytes": mean_slab_bytes,
        "policies": {},
    }
    pol_results: Dict[str, object] = {}

    if "lru" in args.policies:
        t1 = time.perf_counter()
        miss = simulate_lru(req, args.slots)
        dt = time.perf_counter() - t1
        s = summarize(miss, tok_of_req, domain_of_token, n_tokens, mean_slab_bytes=mean_slab_bytes)
        s["elapsed_sec"] = dt
        pol_results["lru"] = s
        print(
            f"  lru      hit={s['hit_rate']*100:.3f}% miss={s['miss_rate']*100:.3f}% "
            f"miss/tok={s['miss_per_tok']:.2f} MiB/tok={s['mib_per_tok']:.2f} ({dt:.2f}s)",
            flush=True,
        )

    next_use = None
    if "belady" in args.policies:
        t1 = time.perf_counter()
        next_use = compute_next_use(req)
        t_nu = time.perf_counter() - t1
        t2 = time.perf_counter()
        miss = simulate_belady(req, args.slots, next_use=next_use)
        dt = time.perf_counter() - t2
        s = summarize(miss, tok_of_req, domain_of_token, n_tokens, mean_slab_bytes=mean_slab_bytes)
        s["elapsed_sec"] = dt
        s["next_use_sec"] = t_nu
        pol_results["belady"] = s
        print(
            f"  belady   hit={s['hit_rate']*100:.3f}% miss={s['miss_rate']*100:.3f}% "
            f"miss/tok={s['miss_per_tok']:.2f} MiB/tok={s['mib_per_tok']:.2f} "
            f"(next_use {t_nu:.2f}s, sim {dt:.2f}s)",
            flush=True,
        )

    if "dual_ema" in args.policies:
        t1 = time.perf_counter()
        miss = simulate_dual_ema(
            req, tok_of_req, args.slots, burst_guard_reqs=args.burst_guard_reqs
        )
        dt = time.perf_counter() - t1
        s = summarize(miss, tok_of_req, domain_of_token, n_tokens, mean_slab_bytes=mean_slab_bytes)
        s["elapsed_sec"] = dt
        s["burst_guard_reqs"] = args.burst_guard_reqs
        s["rls_hazard_term"] = "disabled (p=0)"
        pol_results["dual_ema"] = s
        print(
            f"  dual_ema hit={s['hit_rate']*100:.3f}% miss={s['miss_rate']*100:.3f}% "
            f"miss/tok={s['miss_per_tok']:.2f} MiB/tok={s['mib_per_tok']:.2f} ({dt:.2f}s)",
            flush=True,
        )

    results["policies"] = pol_results
    if "lru" in pol_results and "belady" in pol_results:
        lru = pol_results["lru"]
        bel = pol_results["belady"]
        results["gap_lru_minus_belady_pp"] = (lru["miss_rate"] - bel["miss_rate"]) * 100.0
        results["gap_lru_minus_belady_mib_per_tok"] = lru["mib_per_tok"] - bel["mib_per_tok"]
        print(
            f"  gap lru-belady: {results['gap_lru_minus_belady_pp']:.3f} pp "
            f"({results['gap_lru_minus_belady_mib_per_tok']:.2f} MiB/tok)",
            flush=True,
        )
    if "dual_ema" in pol_results and "belady" in pol_results:
        de = pol_results["dual_ema"]
        bel = pol_results["belady"]
        results["gap_dual_ema_minus_belady_pp"] = (de["miss_rate"] - bel["miss_rate"]) * 100.0
        results["gap_dual_ema_minus_belady_mib_per_tok"] = de["mib_per_tok"] - bel["mib_per_tok"]
        print(
            f"  gap dual_ema-belady: {results['gap_dual_ema_minus_belady_pp']:.3f} pp "
            f"({results['gap_dual_ema_minus_belady_mib_per_tok']:.2f} MiB/tok)",
            flush=True,
        )
    results["elapsed_sec"] = time.perf_counter() - t0
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[sim_belady_v7] wrote {args.json_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
