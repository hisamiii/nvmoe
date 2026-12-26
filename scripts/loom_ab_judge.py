#!/usr/bin/env python3
"""loom_ab_judge.py - serialized 5s A/B judge for loom .loom kernel candidates.

File-locked single-writer evaluator so parallel CPU swarm workers can submit
candidate .loom files with zero /dev/kfd races. Pipeline:

  1. lock          fcntl.flock on /tmp/nemochonk_gpu_judge.lock (single writer)
  2. static gate   CPU compile both sides (--compile-report=details);
                   status OK, hazards=0, spills=0, scf.while=0
  3. sanitizer     CPU compile both sides with --sanitizer=all, rc==0
  4. asan 1-WG     NC16_HAL_ASAN=1 run via --asan-cmd hook (real mode only,
                   timeout 30s); skipped + recorded in dry-run/mock mode
  5. parity        numerical parity via --parity-cmd hook (real mode only)
  6. timing        interleaved ABABA windows: --bench-cmd hook (real mode) or
                   --mock-bench synthetic windows (CPU-only, unit-testable)
  7. card diff     loom_kernel_card occupancy/ISA/economics delta
  8. verdict       ACCEPT only if speedup_p50 - 1 > max(min_speedup,
                   spread_ppm/1e6); anything inside the noise floor is REJECT
  9. ledger        optional --ledger JSONL attempt appended under the lock
                   ({id, hypothesis, verdict, speedup_p50, spread, vgpr_delta,
                   insn_delta}); an "already tried (do not repeat)" summary is
                   printed to stderr before the run

Hard redlines enforced in code:
  - every subprocess runs with HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
    unless --allow-gpu-visibility is explicitly passed together with
    --real-bench --i-own-the-gpu and NEMOCHONK_JUDGE_ALLOW_GPU=1
  - hardware PMC counters are refused: any hook command containing
    'counter-ranges', 'rocprof' or '--profile-data' is rejected up front
  - this tool never opens /dev/kfd, /dev/dri/render*, /dev/accel/* itself

Dry-run/mock mode exercises the entire pipeline on CPU without touching any
GPU/NPU device file.
"""

import argparse
import fcntl
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loom_kernel_card as lk  # noqa: E402

LOCK_PATH_DEFAULT = "/tmp/nemochonk_gpu_judge.lock"
FORBIDDEN_TOKENS = ("counter-ranges", "rocprof", "--profile-data")
MIN_SPEEDUP_DEFAULT = 0.015   # <1.5% inside spread is never accepted


# ---------------------------------------------------------------------------
# subprocess runner: scrubbed env, own process group, group-kill on timeout
# ---------------------------------------------------------------------------

def run_hooked(argv, timeout, env_extra=None, allow_gpu=False):
    """Run argv in its own process group; kill the group on timeout.

    Returns (rc, stdout, stderr). rc==124 on timeout, 127 on missing binary.
    """
    env = dict(os.environ)
    if not allow_gpu:
        env["HIP_VISIBLE_DEVICES"] = ""
        env["ROCR_VISIBLE_DEVICES"] = ""
        env["CUDA_VISIBLE_DEVICES"] = ""
    if env_extra:
        env.update(env_extra)
    try:
        p = subprocess.Popen(
            argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, env=env, start_new_session=True)
    except FileNotFoundError as e:
        return 127, "", str(e)
    try:
        so, se = p.communicate(timeout=timeout)
        return p.returncode, so, se
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(p.pid), 9)
        except (ProcessLookupError, PermissionError):
            pass
        so, se = p.communicate()
        return 124, so, (se or "") + "\ntimeout expired (process group killed)"


def check_hook_cmd(cmd, what):
    """Refuse hook commands that would use hardware PMC counters."""
    low = cmd.lower()
    for tok in FORBIDDEN_TOKENS:
        if tok in low:
            raise SystemExit(
                "refusing %s hook: hardware PMC counters are forbidden "
                "(found %r in %r)" % (what, tok, cmd))


# ---------------------------------------------------------------------------
# file lock
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# attempt ledger (JSONL): do-not-repeat memory for swarm agents
# ---------------------------------------------------------------------------

def load_ledger(path):
    """Load a JSONL attempt ledger; returns list of entries (bad lines skipped)."""
    entries = []
    if not path or not os.path.exists(path):
        return entries
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except ValueError:
                continue
    return entries


def append_ledger(path, entry):
    """Append one JSONL entry. Caller must hold the judge lock (single writer)."""
    with open(path, "a") as f:
        f.write(json.dumps(entry, default=str) + "\n")


def candidate_id(path):
    """Content-hash id for a candidate file (do-not-repeat identity)."""
    try:
        with open(path, "rb") as f:
            return hashlib.sha1(f.read()).hexdigest()[:12]
    except OSError:
        return hashlib.sha1(path.encode()).hexdigest()[:12]


def format_already_tried(entries, current_hypothesis=None, limit=12):
    """Concise 'already tried (do not repeat)' summary (printed to stderr)."""
    if not entries:
        return None
    lines = ["already tried (do not repeat) - %d prior attempt(s):"
             % len(entries)]
    for e in entries[-limit:]:
        lines.append(
            "  id=%s verdict=%s speedup_p50=%s spread_ppm=%s vgpr_delta=%s "
            "insn_delta=%s hyp=%s"
            % (e.get("id"), e.get("verdict"), e.get("speedup_p50"),
               e.get("spread_ppm"), e.get("vgpr_delta"), e.get("insn_delta"),
               (e.get("hypothesis") or "-")[:80]))
    if current_hypothesis:
        h = current_hypothesis.strip().lower()
        dup = [e for e in entries
               if (e.get("hypothesis") or "").strip().lower() == h]
        if dup:
            lines.append("WARNING: hypothesis already tried %d time(s): %r"
                         % (len(dup), current_hypothesis))
    return "\n".join(lines)


def ledger_deltas(card_diff):
    """Max-abs vgpr/insn deltas from a card diff, for the ledger entry."""
    vgpr = insn = None
    if not card_diff or "error" in card_diff:
        return None, None
    for e in card_diff.get("entries") or []:
        if "status" in e:
            continue
        for key, is_vgpr in (("vgpr", True), ("instrs", False)):
            v = e.get(key)
            if isinstance(v, dict) and isinstance(v.get("delta"), (int, float)):
                if is_vgpr:
                    if vgpr is None or abs(v["delta"]) > abs(vgpr):
                        vgpr = v["delta"]
                else:
                    if insn is None or abs(v["delta"]) > abs(insn):
                        insn = v["delta"]
    return vgpr, insn


class JudgeLock:
    """Exclusive flock single-writer lock with holder observability."""

    def __init__(self, path, timeout_s=600.0, poll_s=0.05):
        self.path = path
        self.timeout_s = timeout_s
        self.poll_s = poll_s
        self.fd = None
        self.acquired = False
        self.waited_s = 0.0

    def __enter__(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        deadline = time.monotonic() + self.timeout_s
        while True:
            try:
                fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.acquired = True
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    os.close(self.fd)
                    self.fd = None
                    raise SystemExit(
                        "lock %s not acquired within %.1fs (another judge "
                        "holds it)" % (self.path, self.timeout_s))
                time.sleep(self.poll_s)
        self.waited_s = self.timeout_s - max(0.0, deadline - time.monotonic())
        os.ftruncate(self.fd, 0)
        os.write(self.fd, ("pid=%d time=%s cmd=%s\n" % (
            os.getpid(), time.strftime("%Y-%m-%dT%H:%M:%S"),
            " ".join(sys.argv))).encode())
        os.fsync(self.fd)
        return self

    def __exit__(self, *exc):
        if self.fd is not None:
            try:
                os.ftruncate(self.fd, 0)
                os.fsync(self.fd)
                fcntl.flock(self.fd, fcntl.LOCK_UN)
            finally:
                os.close(self.fd)
                self.fd = None
        return False


# ---------------------------------------------------------------------------
# static gate
# ---------------------------------------------------------------------------

def count_scf_while(text):
    return len(re.findall(r"\bscf\.while\b", text))


def static_gate(report, source_text, ir_text=None):
    """Gate one compiled side. Returns (ok, detail dict)."""
    entries = (report.get("entries") or {}).get("rows") or []
    status = (report.get("status") or {}).get("name")
    hazards = sum(e.get("schedule_hazard_gap_count") or 0 for e in entries)
    spills = sum(e.get("allocation_spill_count") or 0 for e in entries)
    spill_bytes = sum(
        e.get("allocation_materialized_spill_storage_bytes") or 0
        for e in entries)
    reload_bytes = sum(
        e.get("allocation_materialized_reload_bytes") or 0 for e in entries)
    private_bytes = sum(e.get("private_memory_bytes") or 0 for e in entries)
    scf_src = count_scf_while(source_text or "")
    scf_ir = count_scf_while(ir_text) if ir_text else None
    detail = {
        "status": status,
        "entries": len(entries),
        "hazards": hazards,
        "spills": spills,
        "materialized_spill_bytes": spill_bytes,
        "materialized_reload_bytes": reload_bytes,
        "private_bytes": private_bytes,
        "scf_while_source": scf_src,
        "scf_while_ir": scf_ir,
    }
    ok = (status == "OK" and hazards == 0 and spills == 0
          and spill_bytes == 0 and scf_src == 0
          and (scf_ir in (None, 0)))
    return ok, detail


def read_text(path):
    if not path or not os.path.exists(path):
        return None
    with open(path, errors="replace") as f:
        return f.read()


# ---------------------------------------------------------------------------
# timing: mock windows + real hook parsing
# ---------------------------------------------------------------------------

def mock_windows(speedup, spread_ppm, repetitions, seed, base_ms=100.0):
    """Synthetic interleaved ABABA windows (A=base, B=cand).

    ABABA with repetitions=R runs A then R BA pairs: 2R+1 windows total.
    Noise is uniform +/- spread_ppm/2 relative on every window.
    """
    rng = random.Random(seed)
    half = spread_ppm / 2e6
    windows = []

    def noise():
        return 1.0 + rng.uniform(-half, half)

    seq = ["A"] + ["B", "A"] * repetitions
    for side in seq:
        if side == "A":
            ms = base_ms * noise()
        else:
            ms = (base_ms / speedup) * noise()
        windows.append({"side": side, "ms": round(ms, 4)})
    return windows


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return None
    mid = n // 2
    if n % 2:
        return xs[mid]
    return (xs[mid - 1] + xs[mid]) / 2.0


def timing_stats(windows):
    """p50 per side, speedup_p50, spread_ppm, pairwise win rate.

    spread_ppm = max per-side (max-min)/p50 * 1e6.
    pair_win_rate = fraction of (A,B) window pairs where the B (candidate)
    window is faster; a non-parametric check that a phantom p50 gain under
    heavy noise cannot pass on its own.
    """
    a = [w["ms"] for w in windows if w["side"] == "A"]
    b = [w["ms"] for w in windows if w["side"] == "B"]
    if not a or not b:
        return None
    pa, pb = median(a), median(b)
    spread = 0
    for xs, p in ((a, pa), (b, pb)):
        if p:
            spread = max(spread, (max(xs) - min(xs)) / p)
    pairs = [(x, y) for x in a for y in b]
    wins = sum(1 for x, y in pairs if y < x)
    return {
        "base_p50_ms": pa,
        "cand_p50_ms": pb,
        "speedup_p50": pa / pb if pb else None,
        "spread_ppm": round(spread * 1e6, 1),
        "pair_win_rate": round(wins / len(pairs), 4) if pairs else None,
        "pair_count": len(pairs),
        "window_count": len(windows),
        "base_windows": len(a),
        "cand_windows": len(b),
    }


def parse_bench_output(path):
    """Parse a bench hook output JSON into windows [{side, ms}].

    Supported shapes (defensive; the custom hook shape is the primary one):
      {"windows": [{"side": "A"|"B"|"base"|"cand", "ms": float}, ...]}
      {"repetitions": [{"candidate"|"side": ..., "ms"|"duration_ms"|...
                        "timing_ns": {...}}...]}   (loom-benchmark-ish)
    """
    with open(path) as f:
        data = json.load(f)
    windows = []

    def norm_side(v):
        s = str(v).strip().lower()
        if s in ("a", "base", "baseline", "0"):
            return "A"
        if s in ("b", "cand", "candidate", "variant", "1"):
            return "B"
        return None

    def norm_ms(row):
        for key in ("ms", "duration_ms", "ms_tok", "p50_ms"):
            if key in row and isinstance(row[key], (int, float)):
                return float(row[key])
        t = row.get("timing_ns") or row.get("measurement") or {}
        if isinstance(t, dict):
            for key in ("p50", "duration_ns", "operation_timing_ns"):
                v = t.get(key)
                if isinstance(v, dict):
                    v = v.get("p50")
                if isinstance(v, (int, float)):
                    return float(v) / 1e6  # ns -> ms
        return None

    if isinstance(data, dict) and isinstance(data.get("windows"), list):
        for row in data["windows"]:
            side = norm_side(row.get("side"))
            ms = norm_ms(row)
            if side and ms is not None:
                windows.append({"side": side, "ms": ms})
    elif isinstance(data, dict) and isinstance(data.get("repetitions"), list):
        for row in data["repetitions"]:
            side = norm_side(row.get("candidate", row.get("side",
                                                           row.get("candidate_id"))))
            ms = norm_ms(row)
            if side and ms is not None:
                windows.append({"side": side, "ms": ms})
    return windows


# ---------------------------------------------------------------------------
# verdict
# ---------------------------------------------------------------------------

def decide(gates_ok, gate_reasons, stats, min_speedup, min_win_rate=0.75):
    """ACCEPT only beyond the noise floor with a consistent pairwise win rate;
    inside-spread results are never accepted."""
    reasons = list(gate_reasons)
    if not gates_ok:
        return "REJECT", reasons, None
    if stats is None:
        return "REJECT", reasons + ["no timing windows"], None
    speedup = stats["speedup_p50"]
    spread_rel = stats["spread_ppm"] / 1e6
    noise_floor = max(min_speedup, spread_rel)
    win_rate = stats.get("pair_win_rate")
    if speedup is None:
        return "REJECT", reasons + ["speedup undefined"], noise_floor
    if speedup >= 1.0 + noise_floor:
        if win_rate is not None and win_rate < min_win_rate:
            reasons.append(
                "speedup_p50=%.4f exceeds noise floor %.4f but pairwise win "
                "rate %.3f < %.2f (phantom gain under noise); rejected"
                % (speedup, noise_floor, win_rate, min_win_rate))
            return "REJECT", reasons, noise_floor
        reasons.append(
            "speedup_p50=%.4f exceeds noise floor %.4f (min %.3f, spread "
            "%.4f), pairwise win rate %s" % (
                speedup, noise_floor, min_speedup, spread_rel,
                "%.3f" % win_rate if win_rate is not None else "n/a"))
        return "ACCEPT", reasons, noise_floor
    if speedup <= 1.0 - noise_floor:
        reasons.append(
            "regression beyond noise floor: speedup_p50=%.4f < 1-%.4f"
            % (speedup, noise_floor))
        return "REJECT", reasons, noise_floor
    reasons.append(
        "inside noise floor: speedup_p50=%.4f within +/-%.4f (min %.3f, "
        "spread %.4f); not falsely accepted" % (speedup, noise_floor,
                                                min_speedup, spread_rel))
    return "REJECT", reasons, noise_floor


# ---------------------------------------------------------------------------
# main pipeline
# ---------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(
        description="serialized 5s A/B judge for loom kernels (cpu-only "
                    "unless explicitly armed for real mode)")
    p.add_argument("--base", required=True, help="baseline .loom")
    p.add_argument("--cand", required=True, help="candidate .loom")
    p.add_argument("--target", default=lk.GPU_TARGET_DEFAULT)
    p.add_argument("--loom-bin", default=lk.LOOM_BIN_DEFAULT)
    p.add_argument("--lock", default=LOCK_PATH_DEFAULT)
    p.add_argument("--lock-timeout", type=float, default=600.0)
    p.add_argument("--workdir", default=None,
                   help="keep artifacts here (default: tempdir, cleaned)")
    p.add_argument("--dry-run", action="store_true",
                   help="run the full pipeline on CPU with mock timing")
    p.add_argument("--mock-bench", action="store_true",
                   help="use synthetic ABABA timing windows")
    p.add_argument("--mock-speedup", type=float, default=1.08)
    p.add_argument("--mock-spread-ppm", type=float, default=8000.0)
    p.add_argument("--mock-seed", type=int, default=42)
    p.add_argument("--repetitions", type=int, default=3,
                   help="ABABA pairs (windows = 2R+1)")
    p.add_argument("--min-speedup", type=float, default=MIN_SPEEDUP_DEFAULT)
    p.add_argument("--min-win-rate", type=float, default=0.75,
                   help="min fraction of (A,B) window pairs the candidate "
                        "must win for ACCEPT (phantom-gain guard)")
    p.add_argument("--bench-cmd", default=None,
                   help="real timing hook template with {base} {cand} {out}")
    p.add_argument("--asan-cmd", default=None,
                   help="1-WG NC16_HAL_ASAN=1 hook template with {artifact} "
                        "{workdir}; timeout 30s")
    p.add_argument("--parity-cmd", default=None,
                   help="numerical parity hook template with {base} {cand} "
                        "{workdir}")
    p.add_argument("--ir-gate", action="store_true",
                   help="also gate scf.while on the pre-scf IR dump")
    p.add_argument("--real-bench", action="store_true",
                   help="allow real (device) hooks; requires --i-own-the-gpu "
                        "and NEMOCHONK_JUDGE_ALLOW_GPU=1")
    p.add_argument("--i-own-the-gpu", action="store_true",
                   help="acknowledge exclusive GPU ownership (with "
                        "--real-bench)")
    p.add_argument("--allow-gpu-visibility", action="store_true",
                   help="stop scrubbing HIP/ROCR_VISIBLE_DEVICES for hooks "
                        "(real mode only)")
    p.add_argument("--json", default=None, help="write verdict JSON here")
    p.add_argument("--window-budget-ms", type=int, default=5000)
    p.add_argument("--ledger", default=None,
                   help="JSONL attempt ledger path (one entry appended per "
                        "judged candidate; printed as do-not-repeat summary)")
    p.add_argument("--hypothesis", default=None,
                   help="one-line hypothesis being tested (recorded in the "
                        "ledger; duplicates are flagged)")
    args = p.parse_args(argv)

    mock = args.dry_run or args.mock_bench or not args.real_bench
    real = args.real_bench
    if real and not (args.i_own_the_gpu
                     and os.environ.get("NEMOCHONK_JUDGE_ALLOW_GPU") == "1"):
        raise SystemExit(
            "real mode refused: pass --real-bench --i-own-the-gpu and set "
            "NEMOCHONK_JUDGE_ALLOW_GPU=1 (and confirm no other owner, e.g. "
            "#1006, holds /dev/kfd)")
    allow_gpu = bool(real and args.allow_gpu_visibility)
    for name in ("bench_cmd", "asan_cmd", "parity_cmd"):
        cmd = getattr(args, name)
        if cmd:
            check_hook_cmd(cmd, name)

    prior = []
    duplicate_hypothesis = False
    if args.ledger:
        prior = load_ledger(args.ledger)
        summary = format_already_tried(prior, args.hypothesis)
        if summary:
            sys.stderr.write(summary + "\n")
        if args.hypothesis:
            h = args.hypothesis.strip().lower()
            duplicate_hypothesis = any(
                (e.get("hypothesis") or "").strip().lower() == h
                for e in prior)

    import tempfile
    workdir = args.workdir or tempfile.mkdtemp(prefix="loomjudge_")
    os.makedirs(workdir, exist_ok=True)
    verdict = {
        "base": args.base, "cand": args.cand, "target": args.target,
        "mode": "real" if real else ("mock" if mock else "dry-run"),
        "mock": mock, "pmc_used": False,
        "window_budget_ms": args.window_budget_ms,
        "gates": {}, "reasons": [],
    }

    with JudgeLock(args.lock, timeout_s=args.lock_timeout) as lock:
        verdict["gates"]["lock"] = {
            "path": args.lock, "acquired": lock.acquired,
            "holder_pid": os.getpid(), "waited_s": round(lock.waited_s, 3),
        }

        # ---- stage 2: static compile gate (CPU-only) ----
        sides = {}
        for tag, path in (("base", args.base), ("cand", args.cand)):
            comp = lk.compile_loom(path, args.target,
                                   os.path.join(workdir, tag),
                                   args.loom_bin,
                                   dump_prescf=args.ir_gate)
            entry = {"compile_rc": comp["rc"]}
            if comp["rc"] == 0 and os.path.exists(comp["report"]):
                report, skipped = lk.load_report(comp["report"])
                ok, detail = static_gate(
                    report, read_text(path),
                    read_text(comp["ir"]) if args.ir_gate else None)
                entry.update(detail)
                entry["gate_ok"] = ok
                entry["report_path"] = comp["report"]
                entry["artifact"] = comp["artifact"]
                entry["skipped_spans"] = skipped
                sides[tag] = (entry, report, comp)
            else:
                entry["gate_ok"] = False
                entry["stderr_tail"] = (comp["stderr"] or "")[-400:]
                sides[tag] = (entry, None, comp)
            verdict["gates"]["static_" + tag] = entry

        gate_reasons = []
        gates_ok = True
        for tag in ("base", "cand"):
            e = sides[tag][0]
            if not e.get("gate_ok"):
                gates_ok = False
                gate_reasons.append(
                    "%s static gate failed: %s" % (tag, {
                        k: v for k, v in e.items()
                        if k in ("compile_rc", "status", "hazards", "spills",
                                 "materialized_spill_bytes",
                                 "scf_while_source", "scf_while_ir")}))

        # ---- stage 3: sanitizer compile gate (CPU-only) ----
        for tag, path in (("base", args.base), ("cand", args.cand)):
            comp = lk.compile_loom(path, args.target,
                                   os.path.join(workdir, tag + "_san"),
                                   args.loom_bin, sanitizer="all")
            ok = comp["rc"] == 0
            verdict["gates"]["sanitizer_" + tag] = {
                "compile_rc": comp["rc"], "gate_ok": ok,
                "stderr_tail": (comp["stderr"] or "")[-300:] if not ok
                else "",
            }
            if not ok:
                gates_ok = False
                gate_reasons.append("%s sanitizer compile failed rc=%s"
                                    % (tag, comp["rc"]))

        # ---- stage 4: asan 1-WG (real mode only) ----
        asan = {"status": "skipped", "reason": "dry-run/mock mode (cpu-only)"}
        if real and args.asan_cmd:
            art = sides["cand"][0].get("artifact")
            cmd = args.asan_cmd.format(artifact=art, workdir=workdir,
                                       base=sides["base"][0].get("artifact"))
            rc, so, se = run_hooked(
                cmd, timeout=30, allow_gpu=allow_gpu,
                env_extra={"NC16_HAL_ASAN": "1"})
            asan = {"status": "pass" if rc == 0 else "fail", "rc": rc,
                    "stderr_tail": (se or "")[-300:]}
            if rc != 0:
                gates_ok = False
                gate_reasons.append("asan 1-WG run failed rc=%s" % rc)
        elif real:
            asan = {"status": "skipped", "reason": "no --asan-cmd hook"}
        verdict["gates"]["asan_1wg"] = asan

        # ---- stage 5: parity (real mode only) ----
        parity = {"status": "skipped", "reason": "dry-run/mock mode (cpu-only)"}
        if real and args.parity_cmd:
            cmd = args.parity_cmd.format(
                base=sides["base"][0].get("artifact"),
                cand=sides["cand"][0].get("artifact"), workdir=workdir)
            rc, so, se = run_hooked(cmd, timeout=120, allow_gpu=allow_gpu)
            parity = {"status": "pass" if rc == 0 else "fail", "rc": rc,
                      "stderr_tail": (se or "")[-300:]}
            if rc != 0:
                gates_ok = False
                gate_reasons.append("parity hook failed rc=%s" % rc)
        elif real:
            parity = {"status": "skipped", "reason": "no --parity-cmd hook"}
        verdict["gates"]["parity"] = parity

        # ---- stage 6: interleaved ABABA timing ----
        timing = {"mode": None}
        if mock:
            windows = mock_windows(args.mock_speedup, args.mock_spread_ppm,
                                   args.repetitions, args.mock_seed)
            timing = {"mode": "mock", "windows": windows,
                      "mock_speedup": args.mock_speedup,
                      "mock_spread_ppm": args.mock_spread_ppm,
                      "interleave": "ABABA", "repetitions": args.repetitions}
        elif args.bench_cmd:
            out_json = os.path.join(workdir, "bench_out.json")
            cmd = args.bench_cmd.format(
                base=sides["base"][0].get("artifact"),
                cand=sides["cand"][0].get("artifact"), out=out_json,
                workdir=workdir)
            rc, so, se = run_hooked(cmd, timeout=args.window_budget_ms // 1000
                                    + 120, allow_gpu=allow_gpu)
            windows = []
            if rc == 0 and os.path.exists(out_json):
                windows = parse_bench_output(out_json)
            timing = {"mode": "real-hook", "rc": rc, "windows": windows,
                      "stderr_tail": (se or "")[-300:]}
            if rc != 0 or not windows:
                gates_ok = False
                gate_reasons.append(
                    "bench hook failed rc=%s windows=%d" % (rc, len(windows)))
        else:
            timing = {"mode": "none", "windows": []}
            gates_ok = False
            gate_reasons.append("no timing source (mock or --bench-cmd)")
        stats = timing_stats(timing.get("windows") or [])
        timing["stats"] = stats
        verdict["gates"]["timing"] = timing

        # ---- stage 7: card diff ----
        card_diff = None
        if sides["base"][1] is not None and sides["cand"][1] is not None:
            class _A:
                include_key = None
                isa = False
                target = args.target
                mcpu = "gfx1151"
                readelf = lk.READELF_DEFAULT
                objdump = lk.OBJDUMP_DEFAULT
                loom_bin = args.loom_bin
                sanitizer = None
                ir_gate = False
                notes_text = None
            try:
                bside = {"path": args.base, "report": sides["base"][1],
                         "notes": None, "isa": None, "skipped": [],
                         "compile": None}
                cside = {"path": args.cand, "report": sides["cand"][1],
                         "notes": None, "isa": None, "skipped": [],
                         "compile": None}
                bc = lk.build_card(bside, _A)
                cc = lk.build_card(cside, _A)
                card_diff = lk.diff_cards(bc, cc)
            except Exception as e:  # card diff is advisory, never fatal
                card_diff = {"error": str(e)}
        verdict["card_diff"] = card_diff

        # ---- stage 8: verdict ----
        v, reasons, noise_floor = decide(gates_ok, gate_reasons, stats,
                                         args.min_speedup,
                                         args.min_win_rate)
        verdict["verdict"] = v
        verdict["reasons"] = reasons
        verdict["speedup_p50"] = (stats or {}).get("speedup_p50")
        verdict["spread_ppm"] = (stats or {}).get("spread_ppm")
        verdict["noise_floor"] = noise_floor
        verdict["min_speedup"] = args.min_speedup

        # ---- stage 9: attempt ledger (single writer: we hold the lock) ----
        if args.ledger:
            vgpr_delta, insn_delta = ledger_deltas(card_diff)
            entry = {
                "id": candidate_id(args.cand),
                "ts": round(time.time(), 3),
                "base": args.base, "cand": args.cand,
                "hypothesis": args.hypothesis,
                "verdict": v,
                "speedup_p50": verdict.get("speedup_p50"),
                "spread_ppm": verdict.get("spread_ppm"),
                "noise_floor": noise_floor,
                "vgpr_delta": vgpr_delta,
                "insn_delta": insn_delta,
                "gates_ok": gates_ok,
                "mode": verdict.get("mode"),
            }
            append_ledger(args.ledger, entry)
            verdict["ledger"] = {
                "path": args.ledger, "appended_id": entry["id"],
                "prior_attempts": len(prior),
                "duplicate_hypothesis": duplicate_hypothesis,
            }

    out = json.dumps(verdict, indent=1, default=str)
    if args.json:
        with open(args.json, "w") as f:
            f.write(out + "\n")
    print(out)
    return 0 if verdict["verdict"] == "ACCEPT" else 1


if __name__ == "__main__":
    sys.exit(main())
