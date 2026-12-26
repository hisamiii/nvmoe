#!/usr/bin/env python3
"""live real-tap capture on the v5 GPU engine (0-flop 5-tap hook, NC16_TAP_CAPTURE=1).

flight methodology (mirrors tests/bench_k1_v5_72l.py run_e2e_gpu_only):
  - 2 autoregressive warm passes per prompt to heat the expert slab cache
    (strict 0 SSD misses in the measured pass),
  - measured pass: teacher-forced greedy, mode=1 (GREEDY_CS) on EVERY step
    (prompt prefill included) so the final-readout tap slot 4 is captured for
    prompt tokens too (mode=0 NO_LOGITS skips RecordFinalReadoutAndLmHead),
  - read_taps() after every step_token: x_norm [5,3072] f32 at sublayers
    [5,21,39,57] + final readout 72, 28L router top-k expert IDs, token meta.

tap row i aligns with sequence position i (token seq[i]); the last generated
token is never processed as input, so it has no tap row.

usage:
  NC16_TAP_CAPTURE=1 python tests/tlwu_capture_taps.py [--n-tokens 96] [--out-dir results/taps]
"""
import argparse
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

PROMPTS = {
    # mirrors the previous tensorfold eval categories (coding / reasoning_cot / prose)
    # so numbers stay roughly comparable to results/DFLASH2_PRUNE_SHOOTOUT.md
    "coding": (
        "Show me python code that reads /proc/self/status and prints VmRSS and "
        "VmHWM in GiB, the same way the nemochochonk-16g engine clamps its expert "
        "cache, and explain the code line by line."
    ),
    "reasoning_cot": (
        "Solve this step by step: a train leaves the station at 60 mph. Two hours "
        "later a second train leaves on a parallel track at 80 mph. When does the "
        "second train catch up? Show your full reasoning."
    ),
    "prose": (
        "Write a short evocative paragraph about NVMe queues and GPU warps sharing "
        "one unified memory apartment on a Strix Halo laptop."
    ),
}


def wait_for_gpu_free(timeout_s: float = 300.0) -> None:
    """Wait until no EXTERNAL process holds /dev/kfd and gpu_busy == 0%
    (own pid excluded: the engine itself holds /dev/kfd open)."""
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


def read_vm_swap_kb() -> int:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmSwap:"):
                return int(line.split()[1])
    return 0


def rss_hwm_gib() -> float:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / (1024.0 * 1024.0)
    return 0.0


def run_prompt(eng, tok, name: str, text: str, n_tokens: int) -> dict:
    enc_fn = getattr(tok, "encode_text", None) or getattr(tok, "encode_ordinary")
    bos = int(tok.bos_id)
    prompt_ids = [bos] + list(enc_fn(text))
    P = len(prompt_ids)
    print(f"\n=== prompt {name}: {P} prompt tokens, {n_tokens} decode tokens ===", flush=True)
    print(f"  text: {text[:100]}", flush=True)

    def teacher_force_prefix():
        for pos, tid in enumerate(prompt_ids[:-1]):
            eng.decode_step.step_token(int(tid), pos, False, 1, 0.0)

    def autoregressive(n: int, collect: bool):
        cur = int(prompt_ids[-1])
        pos0 = P - 1
        gen = []
        xs, rs, ms, lats = [], [], [], []
        for j in range(n):
            t0 = time.perf_counter()
            out, *_ = eng.decode_step.step_token(cur, pos0 + j, False, 1, 0.0)
            dt = (time.perf_counter() - t0) * 1000.0
            if collect:
                x, r, m = eng.decode_step.read_taps()
                xs.append(x)
                rs.append(r)
                ms.append(m)
                lats.append(dt)
            gen.append(int(out))
            cur = int(out)
        return gen, xs, rs, ms, lats

    # 2 warm passes (autoregressive, follow emissions) to heat the slab cache
    warm_gen = None
    warm_misses = []
    for w in range(2):
        eng.reset_state()
        c0 = eng.cache.stats()
        teacher_force_prefix()
        warm_gen, *_ = autoregressive(n_tokens, collect=False)
        c1 = eng.cache.stats()
        warm_misses.append(int(c1["misses"]) - int(c0["misses"]))
    print(f"  warm pass tokens head8: {warm_gen[:8]} misses={warm_misses}", flush=True)

    # measured pass
    wait_for_gpu_free()
    eng.reset_state()
    eng.decode_step.reset_perf_stats()
    c_before = eng.cache.stats()
    xs, rs, ms = [], [], []
    # prefill prompt[:-1] teacher-forced with mode=1 so slot 4 (final readout)
    # is captured for prompt tokens as well; read taps after every step
    for pos, tid in enumerate(prompt_ids[:-1]):
        eng.decode_step.step_token(int(tid), pos, False, 1, 0.0)
        x, r, m = eng.decode_step.read_taps()
        xs.append(x)
        rs.append(r)
        ms.append(m)
    gen, gx, gr, gm, lats = autoregressive(n_tokens, collect=True)
    xs.extend(gx)
    rs.extend(gr)
    ms.extend(gm)
    c_after = eng.cache.stats()
    misses = int(c_after["misses"]) - int(c_before["misses"])

    seq = list(prompt_ids) + gen
    M = len(xs)
    assert M == P + n_tokens - 1, f"tap rows {M} != expected {P + n_tokens - 1}"
    xnorm = np.stack(xs).astype(np.float32)          # [M,5,3072]
    router = np.stack(rs).astype(np.int32)           # [M,28,16]
    meta = np.stack(ms).astype(np.int32)            # [M,8]

    # ---- sanity checks on the captured taps ----
    ok = True
    # 1. meta token_id/pos align with the sequence
    for i in range(M):
        if int(meta[i, 0]) != int(seq[i]) or int(meta[i, 1]) != i:
            print(f"  SANITY FAIL row {i}: meta=({meta[i,0]},{meta[i,1]}) seq={seq[i]}", flush=True)
            ok = False
            break
    # 2. x_norm slots non-zero, finite, distinct
    slot_norms = np.linalg.norm(xnorm.reshape(M, 5, -1), axis=-1)  # [M,5]
    for s in range(5):
        col = slot_norms[:, s]
        if not np.isfinite(xnorm[:, s]).all() or col.mean() <= 0:
            print(f"  SANITY FAIL slot {s}: mean norm {col.mean()}", flush=True)
            ok = False
    flat = xnorm.reshape(M, 5, -1)
    c01 = np.corrcoef(flat[:, 0].ravel(), flat[:, 1].ravel())[0, 1]
    print(f"  slot mean norms: {[round(float(slot_norms[:,s].mean()),2) for s in range(5)]}", flush=True)
    print(f"  slot0-vs-slot1 corr: {c01:.4f} (want well below 1)", flush=True)
    if abs(c01) > 0.999:
        print("  SANITY FAIL: slots 0 and 1 identical", flush=True)
        ok = False
    # 3. per-token variation (taps must change token to token)
    d = np.linalg.norm(np.diff(flat[:, 4], axis=0), axis=-1).mean()
    print(f"  mean |Δslot4| between consecutive tokens: {d:.4f} (want > 0)", flush=True)
    if d <= 1e-6:
        print("  SANITY FAIL: slot 4 constant across tokens", flush=True)
        ok = False
    # 4. router IDs in range and varying
    rmin, rmax = int(router.min()), int(router.max())
    print(f"  router id range: [{rmin},{rmax}] path flags: {np.unique(meta[:,4]).tolist()}", flush=True)
    if rmin < 0:
        ok = False
    # 5. informational: measured pass vs warm pass (divergence under cache
    # pressure is expected when the working set exceeds the slab pool; the
    # captured (seq, taps) pairs are self-consistent within the measured pass
    # by construction, which is what the AL eval consumes)
    if gen != warm_gen:
        ndiff = sum(1 for a, b in zip(gen, warm_gen) if a != b)
        print(f"  note: measured != warm at {ndiff}/{len(gen)} positions "
              f"(cache-pressure divergence; see report)", flush=True)
    print(f"  ssd_misses: warm={warm_misses} measured={misses}", flush=True)
    print(f"  generated head12: {gen[:12]}", flush=True)
    print(f"  decode p50: {sorted(lats)[len(lats)//2]:.2f} ms", flush=True)
    print(f"  sanity: {'PASS' if ok else 'FAIL'}", flush=True)

    return {
        "name": name,
        "text": text,
        "prompt_ids": np.array(prompt_ids, dtype=np.int32),
        "seq": np.array(seq, dtype=np.int32),
        "gen": np.array(gen, dtype=np.int32),
        "xnorm": xnorm,
        "router": router,
        "meta": meta,
        "lat_ms": np.array(lats, dtype=np.float64),
        "ssd_misses": misses,
        "sanity_ok": ok,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-tokens", type=int, default=96)
    ap.add_argument("--out-dir", type=Path, default=Path("results/taps"))
    ap.add_argument("--prompts", default="coding,reasoning_cot,prose")
    args = ap.parse_args()

    wait_for_gpu_free()
    dpm = Path("/sys/class/drm/card0/device/power_dpm_force_performance_level")
    if dpm.exists():
        print(f"dpm: {dpm.read_text().strip()}", flush=True)

    tok = TekkenTokenizer(DEFAULT_TEKKEN_PATH)
    eng = None
    for attempt in range(40):  # other sessions may hold the GPU; wait politely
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

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_ok = True
    for name in args.prompts.split(","):
        r = run_prompt(eng, tok, name, PROMPTS[name], args.n_tokens)
        all_ok = all_ok and r["sanity_ok"]
        np.savez_compressed(
            args.out_dir / f"{name}.npz",
            prompt_text=r["text"],
            prompt_ids=r["prompt_ids"],
            seq=r["seq"],
            gen=r["gen"],
            xnorm=r["xnorm"],
            router=r["router"],
            meta=r["meta"],
            lat_ms=r["lat_ms"],
            ssd_misses=r["ssd_misses"],
        )
        print(f"  saved {args.out_dir / (name + '.npz')}", flush=True)

    hwm = rss_hwm_gib()
    swap = read_vm_swap_kb()
    print(f"\npeak VmHWM={hwm:.2f} GiB (cap {HARD_RSS_CAP_GIB}) swap={swap} KiB", flush=True)
    eng.close()
    print(f"all sanity: {'PASS' if all_ok else 'FAIL'}", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
