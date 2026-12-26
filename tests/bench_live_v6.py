#!/usr/bin/env python3
"""Live 72L e2e_gpu benchmark with configurable expert cache, warmup, and GPU metrics.

usage: bench_live_v6.py [n_tokens] [expert_cache_gib] [warmup_tokens] [model_path]

reports per-token ms, p50/min/mean/max, tok/s, peak RSS, swap, GPU SCLK/MCLK/W.
with NC16_HAL_PROFILE=1 the runtime prints a per-kernel stage breakdown at exit.
"""
import sys, time, json, os
sys.path.insert(0, '.')
from pathlib import Path

from engine.config import DEFAULT_NC16_PATH, DEFAULT_HSACO_DIR
from engine.model_engine import NemoChonkEngine, SamplingParams


def read_gpu_metrics():
    metrics = {}
    for card in sorted(Path("/sys/class/drm").glob("card*")):
        dev = card / "device"
        if not dev.exists():
            continue
        for f in ["pp_dpm_sclk", "gpu_clock_gfx", "sclk"]:
            p = dev / f
            if p.exists():
                try:
                    metrics["sclk"] = p.read_text().strip().split("\n")[0][:80]
                except Exception:
                    pass
        for f in ["pp_dpm_mclk", "gpu_clock_mem", "mclk"]:
            p = dev / f
            if p.exists():
                try:
                    metrics["mclk"] = p.read_text().strip().split("\n")[0][:80]
                except Exception:
                    pass
        for f in ["power1_average", "power1_input"]:
            p = dev / "hwmon" / f
            if not p.exists():
                for h in dev.glob("hwmon/hwmon*"):
                    p2 = h / f
                    if p2.exists():
                        p = p2
                        break
            if p.exists():
                try:
                    val = int(p.read_text().strip())
                    metrics["power_w"] = val / 1_000_000.0
                except Exception:
                    pass
        p = dev / "gpu_busy_percent"
        if p.exists():
            try:
                metrics["gpu_busy"] = int(p.read_text().strip())
            except Exception:
                pass
        break
    return metrics


def rss_swap():
    rss = swap = hwm = None
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                rss = line.split()[1]
            elif line.startswith("VmHWM:"):
                hwm = line.split()[1]
            elif line.startswith("VmSwap:"):
                swap = line.split()[1]
    return rss, hwm, swap


def main():
    n_tokens = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    cache_gib = float(sys.argv[2]) if len(sys.argv) > 2 else 6.0
    warmup = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    model = sys.argv[4] if len(sys.argv) > 4 else str(DEFAULT_NC16_PATH)
    profile = os.environ.get("NC16_HAL_PROFILE", "0") == "1"

    print(f"=== live 72l e2e_gpu bench v6 (n={n_tokens}, cache={cache_gib} GiB, "
          f"warmup={warmup}, profile={profile}) ===", flush=True)
    print(f"model: {model}", flush=True)
    print(f"pre: {json.dumps(read_gpu_metrics())}", flush=True)

    eng = NemoChonkEngine(
        nc16_path=model,
        backend='loom_gpu',
        expert_cache_gib=cache_gib,
        hsaco_dir=str(DEFAULT_HSACO_DIR),
    )
    print("engine created", flush=True)
    rss, hwm, swap = rss_swap()
    print(f"post-load: VmRSS={rss} kB VmHWM={hwm} kB VmSwap={swap} kB", flush=True)

    prompt = [1, 2, 3, 4, 5]
    params = SamplingParams(max_tokens=warmup, temperature=0.0)
    t0 = time.time()
    for tok, stats in eng.generate_stream(prompt, params):
        pass
    print(f"warmup ({warmup} tok): {(time.time()-t0)*1000:.1f} ms", flush=True)

    times = []
    params = SamplingParams(max_tokens=n_tokens, temperature=0.0)
    eng.reset_state()
    t0 = time.time()
    prev = t0
    for i, (tok, stats) in enumerate(eng.generate_stream(prompt, params, use_prefix_cache=False)):
        now = time.time()
        dt_ms = (now - prev) * 1000
        times.append(dt_ms)
        prev = now
        hit = getattr(stats, "rls_hit_rate", None)
        hits = getattr(stats, "rls_hits", None)
        misses = getattr(stats, "rls_misses", None)
        print(f"  tok {i}: {tok} ({dt_ms:.1f} ms) hit_rate={hit} hits={hits} misses={misses}", flush=True)
    total_ms = (time.time() - t0) * 1000

    print(f"post: {json.dumps(read_gpu_metrics())}", flush=True)
    rss, hwm, swap = rss_swap()
    print(f"peak: VmRSS={rss} kB VmHWM={hwm} kB VmSwap={swap} kB", flush=True)

    decode_times = times[1:] if len(times) > 1 else times
    if decode_times:
        s = sorted(decode_times)
        p50 = s[len(s) // 2]
        mean = sum(decode_times) / len(decode_times)
        print(f"\n=== results ({len(decode_times)} decode tokens, total {total_ms:.0f} ms) ===")
        print(f"min={s[0]:.3f} ms  p50={p50:.3f} ms  mean={mean:.3f} ms  max={s[-1]:.3f} ms")
        print(f"tok/s: p50={1000/p50:.2f}  mean={1000/mean:.2f}  min_ms={1000/s[0]:.2f}")

    eng.close()
    print("done", flush=True)


if __name__ == "__main__":
    main()
