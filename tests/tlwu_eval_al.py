#!/usr/bin/env python3
"""offline acceptance-length (AL) evaluation of the tlwu DFlash2 drafter on REAL
captured target taps (tests/tlwu_capture_taps.py output).

methodology (teacher-forced, flight-style):
  - target trajectory + per-position taps come from a live v5 GPU decode
    (greedy, mode=1); the target's greedy tokens are the exact ground truth,
    so comparing the drafter's draft chain against them IS exact greedy
    verification (verify_draft_chain_greedy_exact semantics).
  - at every eval position e (anchor = seq[e], context = taps[0..e-1]) the
    drafter proposes a 15-token chain (block 16: anchor embed + 15 mask
    embeds, causal in-block) and we count the accepted prefix vs the target's
    actual next tokens.
  - candidate top-32 + unary logits come from the target's EXACT bf16
    output.weight decoded from the .nc16 (v5 stores it as BF16_SHIFT_K2,
    codec 4; decoded on CPU via libnc16_npu_repack.so, see load_exact_lm_head);
    token embeddings likewise from the .nc16 tok_embeddings section
    (anchor + mask token 999).

validation built in: slot-4 (final readout) tap @ output.weight.T argmax must
reproduce the target's next greedy token (checks taps + lm head + trajectory).

variants (core quantization A/B, shared exact bf16 CandidateSelector so the
chain walk is identical across variants):
  bf16   - full BF16 checkpoint (model.safetensors, 81 tensors)
  mxfp4  - core weights quant_dequant_mxfp4 (== pack/unpack, 0-drift verified;
           ~215.5 MiB packed core per results/TLWU_DFLASH2_SHOOTOUT.md)
  q3_g64 - the real packed artifact dflash2_tlwu_q3.bin (164.85 MiB, 78
           tensors) + bf16 selector attached from the safetensors

run with a torch-capable python, e.g.:
  LD_LIBRARY_PATH=<rocm llvm lib> /home/q/Downloads/bin/python tests/tlwu_eval_al.py
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")
import numpy as np
import torch

from engine.archive import Nc16Archive
from engine.dflash2_drafter import (
    DFlash2Drafter,
    load_dflash2_pruned_bin,
    quant_dequant_mxfp4,
)

NC16 = Path("/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v5.nc16")
TLWU_DIR = Path("/home/q/Development/Projects/nemochonk-16g/models/dflash2-tlwu")
MASK_TOKEN_ID = 999
BLOCK = 16
TOP_K = 32

QUANT_KEYS = (
    ".mlp.gate_proj.weight", ".mlp.up_proj.weight", ".mlp.down_proj.weight",
    ".self_attn.q_proj.weight", ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight", ".self_attn.o_proj.weight",
    "attention_conv.kernel_projection.weight", "mlp_conv.kernel_projection.weight",
)


def load_exact_lm_head(arch: Nc16Archive) -> torch.Tensor:
    """Exact bf16 output.weight [vocab, hidden] decoded from the .nc16.

    v5 archives store output.weight as NC16_CODEC_BF16_SHIFT_K2 (codec 4),
    NOT raw bf16, so a raw byte read at file_offset yields compressed-stream
    garbage (this previously made slot-4 validation score 0%). Decode via the
    runtime's multithreaded CPU repack library (libnc16_npu_repack.so,
    nc16_repack_decode_dense_bf16_mt): pure host file decode, no NPU or GPU
    device is opened.
    """
    import ctypes

    td = arch.dense_toc["output.weight"]
    shape = [int(td.shape[i]) for i in range(int(td.ndim))]
    vocab, hidden = int(shape[0]), int(shape[1])
    assert int(td.dtype) == 1, f"output.weight dtype {int(td.dtype)} != BF16 (1)"
    so = Path(__file__).resolve().parents[1] / "runtime" / "build" / "libnc16_npu_repack.so"
    lib = ctypes.CDLL(str(so))
    lib.nc16_repack_open.restype = ctypes.c_void_p
    lib.nc16_repack_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.nc16_repack_decode_dense_bf16_mt.restype = ctypes.c_int
    lib.nc16_repack_decode_dense_bf16_mt.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.nc16_repack_last_error.restype = ctypes.c_char_p
    lib.nc16_repack_close.argtypes = [ctypes.c_void_p]
    ctx = lib.nc16_repack_open(str(arch.path).encode(), 16, 0)
    if not ctx:
        raise RuntimeError(f"nc16_repack_open failed: {lib.nc16_repack_last_error()!r}")
    try:
        u16 = np.empty(vocab * hidden, dtype=np.uint16)
        out_n = ctypes.c_uint32(0)
        out_k = ctypes.c_uint32(0)
        rc = lib.nc16_repack_decode_dense_bf16_mt(
            ctx,
            b"output.weight",
            u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            vocab * hidden,
            ctypes.byref(out_n),
            ctypes.byref(out_k),
        )
        if rc != 0:
            raise RuntimeError(
                f"nc16_repack_decode_dense_bf16_mt failed: {lib.nc16_repack_last_error()!r}"
            )
        assert (int(out_n.value), int(out_k.value)) == (vocab, hidden)
    finally:
        lib.nc16_repack_close(ctx)
    w = torch.from_numpy(u16).view(torch.bfloat16).reshape(vocab, hidden)
    assert w.shape == (vocab, hidden)
    return w


def topk_logits(lm_head: torch.Tensor, h: torch.Tensor, k: int = TOP_K, chunk: int = 32768):
    """Exact top-k token ids + raw logits for h [S, hidden] against the bf16 lm head."""
    hf = h.float()
    S = hf.shape[0]
    vocab = lm_head.shape[0]
    best_v = torch.full((S, k), -float("inf"))
    best_i = torch.zeros((S, k), dtype=torch.long)
    for c0 in range(0, vocab, chunk):
        c1 = min(vocab, c0 + chunk)
        lg = hf @ lm_head[c0:c1].float().t()  # [S, c1-c0]
        v, i = torch.topk(lg, k=min(k, c1 - c0), dim=-1)
        allv = torch.cat([best_v, v], dim=-1)
        alli = torch.cat([best_i, i + c0], dim=-1)
        best_v, idx = torch.topk(allv, k=k, dim=-1)
        best_i = torch.gather(alli, -1, idx)
    return best_i, best_v


def build_variant(name: str) -> DFlash2Drafter:
    if name == "bf16":
        return DFlash2Drafter.from_checkpoint(TLWU_DIR, device="cpu", dtype=torch.bfloat16)
    if name == "mxfp4":
        dr = DFlash2Drafter.from_checkpoint(TLWU_DIR, device="cpu", dtype=torch.bfloat16)
        w = dr.clone_weights(include_selector=True)
        for k in list(w.keys()):
            if k.startswith("candidate_selector."):
                continue  # shared exact bf16 selector across variants
            if any(k.endswith(sfx) for sfx in QUANT_KEYS) or k == "fc.weight":
                w[k] = quant_dequant_mxfp4(w[k].float()).to(torch.bfloat16)
        return DFlash2Drafter(dr.cfg, w, device="cpu", dtype=torch.bfloat16)
    if name == "q3_g64":
        dr, hdr = load_dflash2_pruned_bin(TLWU_DIR / "dflash2_tlwu_q3.bin", device="cpu")
        # attach the shared exact bf16 CandidateSelector from the safetensors
        from safetensors import safe_open
        sel = {}
        with safe_open(str(TLWU_DIR / "model.safetensors"), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("candidate_selector."):
                    sel[k] = f.get_tensor(k)
        w = dr.clone_weights(include_selector=False)
        w.update(sel)
        return DFlash2Drafter(dr.cfg, w, device="cpu", dtype=torch.bfloat16)
    raise ValueError(name)


def eval_capture(dr: DFlash2Drafter, cap: dict, lm_head: torch.Tensor,
                 emb_cache: dict, arch: Nc16Archive, max_positions: int = 0) -> dict:
    seq = cap["seq"].astype(np.int64)
    xnorm = cap["xnorm"]  # [M,5,3072] f32, row i <-> position i
    P = len(cap["prompt_ids"])
    N = len(cap["gen"])
    total = len(seq)
    M = xnorm.shape[0]
    assert M == total - 1

    def emb(tid: int) -> torch.Tensor:
        if tid not in emb_cache:
            row = arch.read_embedding_row_f32(tid)
            emb_cache[tid] = torch.from_numpy(row.copy()).to(torch.bfloat16)
        return emb_cache[tid]

    mask_emb = emb(MASK_TOKEN_ID)
    taps_concat = torch.from_numpy(xnorm.reshape(M, 5 * 3072)).to(torch.bfloat16)

    dr.reset_kv()
    ctx = 0
    e0 = P - 1
    e1 = total - 1  # last eval position: anchor seq[total-2], predicts seq[total-1]
    if max_positions:
        e1 = min(e1, e0 + max_positions)
    accepted_list = []
    step_hit = {j: 0 for j in range(BLOCK - 1)}   # draft position j matched
    step_n = {j: 0 for j in range(BLOCK - 1)}      # calls where position j existed
    n_calls = 0
    t0 = time.time()
    for e in range(e0, e1):
        while ctx < e:
            dr.ingest_context_taps(taps_concat[ctx:ctx + 1], torch.tensor([ctx]))
            ctx += 1
        anchor = int(seq[e])
        q_emb = torch.stack([emb(anchor)] + [mask_emb] * (BLOCK - 1))
        q_pos = torch.arange(e, e + BLOCK)
        h_out = dr.forward_block(q_emb, q_pos)
        h_sample = h_out[1:]
        cand_ids, unary = topk_logits(lm_head, h_sample)
        chosen, _probs = dr.select_candidates_greedy(h_sample, cand_ids, unary, anchor)
        avail = total - (e + 1)
        k = min(BLOCK - 1, avail)
        acc = 0
        for j in range(k):
            step_n[j] += 1
            if int(chosen[j]) == int(seq[e + 1 + j]):
                acc += 1
                step_hit[j] += 1
            else:
                break
        accepted_list.append(acc)
        n_calls += 1
    dt = time.time() - t0
    acc_arr = np.array(accepted_list, dtype=np.float64)
    steps = {f"s{j}": (step_hit[j] / step_n[j] if step_n[j] else None) for j in range(6)}
    return {
        "n_calls": n_calls,
        "al_accepted_mean": float(acc_arr.mean()),
        "al_emitted_mean": float(acc_arr.mean() + 1.0),
        "al_accepted_median": float(np.median(acc_arr)),
        "step_rates": steps,
        "step_hit": {str(j): step_hit[j] for j in range(6)},
        "step_n": {str(j): step_n[j] for j in range(6)},
        "eval_sec": round(dt, 1),
        "accepted_hist": np.bincount(acc_arr.astype(int), minlength=BLOCK).tolist(),
    }


def validate_slot4(cap: dict, lm_head: torch.Tensor) -> dict:
    """slot-4 (final readout) tap @ lm_head.T argmax must equal next greedy token.

    Only positions whose NEXT token was actually generated by the target are
    checked (i >= P-1): prompt positions are teacher-forced, so seq[i+1] there
    is a human prompt token, not the model's greedy choice (checking those
    previously made validation score ~76% instead of 100%).
    """
    seq = cap["seq"].astype(np.int64)
    xnorm = cap["xnorm"]
    M = xnorm.shape[0]
    P = len(cap["prompt_ids"])
    h = torch.from_numpy(xnorm[:, 4, :]).float()  # [M,3072]
    match = 0
    n = 0
    for i in range(P - 1, M, 7):  # sample every 7th generated position
        if i + 1 >= len(seq):
            break
        lg = h[i:i + 1] @ lm_head.float().t()
        am = int(torch.argmax(lg, dim=-1).item())
        n += 1
        if am == int(seq[i + 1]):
            match += 1
    return {"checked": n, "argmax_match": match, "rate": match / max(1, n)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--taps-dir", type=Path, default=Path("results/taps"))
    ap.add_argument("--variants", default="bf16,mxfp4,q3_g64")
    ap.add_argument("--max-positions", type=int, default=0)
    ap.add_argument("--out-json", type=Path, default=Path("results/tlwu_al_results.json"))
    ap.add_argument("--skip-validation", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(max(1, (len(__import__("os").sched_getaffinity(0)) // 2)))
    print(f"torch threads: {torch.get_num_threads()}", flush=True)

    arch = Nc16Archive(NC16)
    print("loading exact bf16 lm_head from nc16 ...", flush=True)
    t0 = time.time()
    lm_head = load_exact_lm_head(arch)
    print(f"lm_head {tuple(lm_head.shape)} loaded in {time.time()-t0:.1f}s", flush=True)

    caps = {}
    for f in sorted(args.taps_dir.glob("*.npz")):
        d = np.load(f, allow_pickle=False)
        caps[f.stem] = {k: d[k] for k in d.files}
        print(f"loaded capture {f.stem}: seq={len(caps[f.stem]['seq'])} "
              f"taps={caps[f.stem]['xnorm'].shape}", flush=True)

    results = {"variants": {}, "validation": {}}
    if not args.skip_validation:
        for name, cap in caps.items():
            v = validate_slot4(cap, lm_head)
            results["validation"][name] = v
            print(f"validation[{name}]: slot4 argmax == next greedy token: "
                  f"{v['argmax_match']}/{v['checked']} ({v['rate']*100:.1f}%)", flush=True)

    emb_cache = {}
    for variant in args.variants.split(","):
        print(f"\n=== variant {variant} ===", flush=True)
        t0 = time.time()
        dr = build_variant(variant)
        print(f"built in {time.time()-t0:.1f}s; selector={dr.has_selector}", flush=True)
        results["variants"][variant] = {}
        for name, cap in caps.items():
            r = eval_capture(dr, cap, lm_head, emb_cache, arch, args.max_positions)
            results["variants"][variant][name] = r
            sr = " ".join(f"{k}={v*100:.1f}%" for k, v in r["step_rates"].items() if v is not None)
            print(f"  {name}: calls={r['n_calls']} AL(acc)={r['al_accepted_mean']:.3f} "
                  f"AL(emit)={r['al_emitted_mean']:.3f} med={r['al_accepted_median']:.1f} "
                  f"[{sr}] ({r['eval_sec']}s)", flush=True)
        del dr
        gc.collect()

    # pooled across prompts (call-weighted, step rates from raw counts)
    for variant, per in results["variants"].items():
        names = [n for n in per if n != "pooled"]
        tot_calls = sum(per[n]["n_calls"] for n in names)
        pooled = {
            "n_calls": tot_calls,
            "al_accepted_mean": sum(per[n]["al_accepted_mean"] * per[n]["n_calls"] for n in names) / max(1, tot_calls),
            "al_emitted_mean": sum(per[n]["al_emitted_mean"] * per[n]["n_calls"] for n in names) / max(1, tot_calls),
            "step_rates": {},
        }
        for j in range(6):
            hit = sum(per[n]["step_hit"][str(j)] for n in names)
            n = sum(per[n]["step_n"][str(j)] for n in names)
            pooled["step_rates"][f"s{j}"] = (hit / n) if n else None
        results["variants"][variant]["pooled"] = pooled
        sr = " ".join(f"s{j}={pooled['step_rates'][f's{j}']*100:.1f}%"
                      for j in range(6) if pooled["step_rates"][f"s{j}"] is not None)
        print(f"  POOLED {variant}: calls={tot_calls} "
              f"AL(acc)={pooled['al_accepted_mean']:.3f} AL(emit)={pooled['al_emitted_mean']:.3f} [{sr}]",
              flush=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2, default=str) + "\n")
    print(f"\nwrote {args.out_json}", flush=True)
    arch.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
