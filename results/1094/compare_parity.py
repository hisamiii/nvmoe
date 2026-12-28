#!/usr/bin/env python3
import json, pathlib, numpy as np
ROOT = pathlib.Path("/home/q/Development/Projects/nemochonk-16g")
def e4m3_lut():
    b = np.arange(256, dtype=np.uint32)
    sign = np.where((b & 0x80) != 0, -1.0, 1.0)
    exp = ((b >> 3) & 0xF).astype(np.int32)
    mant = (b & 0x7).astype(np.float64)
    val = np.where(exp == 0, sign * (mant / 512.0),
                   sign * (1.0 + mant / 8.0) * np.ldexp(1.0, exp - 7))
    val[0x7F] = 0.0; val[0xFF] = 0.0
    return val.astype(np.float32)
LUT = e4m3_lut()
def cos(a, b):
    af = a.astype(np.float64).ravel(); bf = b.astype(np.float64).ravel()
    d = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return 1.0 if d == 0.0 else float(np.dot(af, bf) / d)
base = json.load(open(ROOT / "results/1094/baseline_e2e.json"))
after = json.load(open(ROOT / "results/1094/after_e2e.json"))
out = []
print(f"{'L':>5} {'wall_b':>7} {'wall_a':>7} {'d%':>6} | {'cos_str':>9} {'cos_gdp':>9} {'cos_kv':>9} {'kv_exact%':>9} {'route_exact%':>12} finite")
for rb, ra in zip(base, after):
    L = rb["L"]
    db = np.load(ROOT / f"results/1094/baseline/L{L}.npz")
    da = np.load(ROOT / f"results/1094/after/L{L}.npz")
    cs = cos(db["h_block"], da["h_block"])
    cs_final = cos(db["final_streams"], da["final_streams"])
    cg = cos(db["gdp_state_f32"], da["gdp_state_f32"])
    kvb, kva = db["dsa_kv_fp8"], da["dsa_kv_fp8"]
    ckv = cos(LUT[kvb], LUT[kva])
    kv_exact = 100.0 * float(np.mean(kvb == kva))
    route_exact = 100.0 * float(np.mean(db["expert_ids"] == da["expert_ids"]))
    finite = bool(np.all(np.isfinite(da["h_block"])) and np.all(np.isfinite(da["gdp_state_f32"])) and np.all(np.isfinite(da["final_streams"])))
    dw = 100.0 * (ra["wall_s"] - rb["wall_s"]) / rb["wall_s"]
    print(f"{L:5d} {rb['wall_s']:7.3f} {ra['wall_s']:7.3f} {dw:+6.2f} | {cs:9.6f} {cg:9.6f} {ckv:9.6f} {kv_exact:9.4f} {route_exact:12.4f} {finite} (final_streams cos={cs_final:.6f})")
    out.append({"L": L, "wall_baseline_s": rb["wall_s"], "wall_after_s": ra["wall_s"], "wall_delta_pct": dw,
                "cos_h_block": cs, "cos_final_streams": cs_final, "cos_gdp": cg, "cos_kv": ckv,
                "kv_exact_pct": kv_exact, "route_exact_pct": route_exact, "finite": finite})
(ROOT / "results/1094/parity_baseline_vs_after.json").write_text(json.dumps(out, indent=2))
