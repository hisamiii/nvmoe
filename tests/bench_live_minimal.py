#!/usr/bin/env python3
"""Minimal live 72L e2e_gpu benchmark with GPU metrics logging."""
import sys, time, json, os, subprocess
sys.path.insert(0, '.')
from pathlib import Path

from engine.config import DEFAULT_NC16_PATH, DEFAULT_HSACO_DIR
from engine.model_engine import NemoChonkEngine, SamplingParams

def read_gpu_metrics():
    """Read SCLK/MCLK/FCLK/power from sysfs."""
    metrics = {}
    for card in sorted(Path("/sys/class/drm").glob("card*")):
        dev = card / "device"
        if not dev.exists():
            continue
        # SCLK
        for f in ["pp_dpm_sclk", "gpu_clock_gfx", "sclk"]:
            p = dev / f
            if p.exists():
                try:
                    metrics["sclk"] = p.read_text().strip().split("\n")[0][:80]
                except: pass
        # MCLK
        for f in ["pp_dpm_mclk", "gpu_clock_mem", "mclk"]:
            p = dev / f
            if p.exists():
                try:
                    metrics["mclk"] = p.read_text().strip().split("\n")[0][:80]
                except: pass
        # power
        for f in ["power1_average", "power1_input"]:
            p = dev / "hwmon" / f
            if not p.exists():
                hwmons = list(dev.glob("hwmon/hwmon*"))
                for h in hwmons:
                    p2 = h / f
                    if p2.exists():
                        p = p2
                        break
            if p.exists():
                try:
                    val = int(p.read_text().strip())
                    metrics["power_uw"] = val
                    metrics["power_w"] = val / 1_000_000.0
                except: pass
        # busy
        p = dev / "gpu_busy_percent"
        if p.exists():
            try:
                metrics["gpu_busy"] = int(p.read_text().strip())
            except: pass
        break
    return metrics

def main():
    n_tokens = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    profile = os.environ.get("NC16_HAL_PROFILE", "0") == "1"

    print(f"=== live 72l e2e_gpu benchmark (n={n_tokens}, profile={profile}) ===")
    print(f"model: {DEFAULT_NC16_PATH}")

    # pre-run metrics
    m0 = read_gpu_metrics()
    print(f"pre: {json.dumps(m0)}")

    eng = NemoChonkEngine(
        nc16_path=str(DEFAULT_NC16_PATH),
        backend='loom_gpu',
        hsaco_dir=str(DEFAULT_HSACO_DIR),
    )
    print("engine created")

    # warmup: 3 tokens
    prompt = [1, 2, 3, 4, 5]
    params = SamplingParams(max_tokens=3, temperature=0.0)
    t0 = time.time()
    for tok, stats in eng.generate_stream(prompt, params):
        pass
    warmup_ms = (time.time() - t0) * 1000
    print(f"warmup (3 tok): {warmup_ms:.1f} ms")

    # measured run
    times = []
    toks = []
    params = SamplingParams(max_tokens=n_tokens, temperature=0.0)
    eng.reset_state()
    t0 = time.time()
    prev = t0
    for i, (tok, stats) in enumerate(eng.generate_stream(prompt, params, use_prefix_cache=False)):
        now = time.time()
        dt_ms = (now - prev) * 1000
        times.append(dt_ms)
        toks.append(int(tok))
        prev = now
        if i < 3 or i >= n_tokens - 2:
            print(f"  tok {i}: {tok} ({dt_ms:.1f} ms)")

    total_ms = (time.time() - t0) * 1000
    print(f"TOKENS {toks}", flush=True)

    # post-run metrics
    m1 = read_gpu_metrics()
    print(f"post: {json.dumps(m1)}")

    # stats
    decode_times = times[1:] if len(times) > 1 else times  # skip first (prefill overlap)
    if decode_times:
        s = sorted(decode_times)
        p50 = s[len(s) // 2]
        mean = sum(decode_times) / len(decode_times)
        mn = s[0]
        mx = s[-1]
        print(f"\n=== results ({len(decode_times)} decode tokens) ===")
        print(f"min={mn:.3f} ms  p50={p50:.3f} ms  mean={mean:.3f} ms  max={mx:.3f} ms")
        print(f"tok/s: p50={1000/p50:.2f}  mean={1000/mean:.2f}")

    # RSS
    try:
        with open(f"/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    print(f"peak RSS: {line.strip()}")
                if line.startswith("VmSwap:"):
                    print(f"swap: {line.strip()}")
    except: pass

    eng.close()
    print("done")

if __name__ == "__main__":
    main()
