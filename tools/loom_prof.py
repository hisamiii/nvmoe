#!/usr/bin/env python3
"""loom_prof.py - Unified native Loom profiler for gfx1151 GPU & XDNA2 NPU.

ZERO rocprofv3 PMC (banned on gfx1151), ZERO HIP dependency.
CPU-only by default: every compile/analysis subprocess runs with
HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES="" and
never opens /dev/kfd or /dev/accel/accel0 unless `--live-clock` is explicitly
requested for XDNA2 clock metadata.

Subcommands:
  gpu          Build a unified GPU profiler card from HAL JSON/log trace,
               .loom / compile-report, and optional in-kernel clock probe dump.
  npu          Build a unified XDNA2 NPU profiler card from .loom / report,
               psamp PC samples, pmap PC->line map, and H-clock metadata.
  inject       Inject zero-VGPR-perturbation hardware clock probes into a
               GPU .loom kernel (with optional --verify-isa CPU compile check).
  strip        Strip injected probes from a .loom file (0% prod overhead).
  diff         Compare baseline.json vs candidate.json (per-kernel, queue
               bubble, and per-region/per-PC cycle & stall deltas).
  sqtt-status  Report primary-source KFD / libamdf SQTT feasibility status.

Convenience shorthand:
  python3 tools/loom_prof.py --diff baseline.json candidate.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TOOLS_DIR)
SCRIPTS_DIR = os.path.join(REPO_ROOT, "scripts")
for _p in (TOOLS_DIR, SCRIPTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import loom_probe as lp  # noqa: E402
import loom_npu_prof as lnp  # noqa: E402

try:
    import loom_kernel_card as lkc  # noqa: E402
except ImportError:
    lkc = None

GFX1151_DRAM_FLOOR_GBPS = 250.0
GFX1151_CUS = 40
GFX1151_SIMDS = 160

SQTT_STATUS_REPORT = {
    "target": "gfx1151 (AMD Strix Halo RDNA3.5)",
    "sqtt_supported_without_pmc": False,
    "kfd_ioctl_sqtt_present": False,
    "libamdf_sqtt_present": False,
    "primary_sources": [
        "/usr/include/linux/kfd_ioctl.h: 0 SQTT/THREAD_TRACE/PC_SAMPLE ioctls; only AMDKFD_IOC_GET_CLOCK_COUNTERS + KFD_IOC_EVENT_PROFILE_EVENT + AMDKFD_IOC_DBG_TRAP",
        "/home/q/Development/Scratch/loom-0.3/hrx-system/runtime/src/iree/hal/driver/amd/gpu/profile.c: iree_hal_amd_gpu_profile_begin() admits ONLY QUEUE_EVENTS | DISPATCH_EVENTS | EXECUTABLE_METADATA and returns IREE_STATUS_UNIMPLEMENTED for counter sets or executable traces",
    ],
    "why_no_sqtt_prototype": (
        "Enabling hardware SQTT on gfx1151 requires privileged SQ_THREAD_TRACE_* / "
        "GRBM_GFX_INDEX writes via aqlprofile/PM4 vendor packets on the same MEC/CP "
        "profiler block banned on Strix Halo (known KFD wedge). We refuse to guess "
        "or risk a GPU hang."
    ),
    "native_safe_alternative": (
        "1) Native AQL dispatch start/end GPU clock timestamps (NC16_HAL_PROFILE=1 "
        "+ NC16_HAL_PROFILE_JSON=<path>) for exact per-dispatch time & intra/inter-CB "
        "queue bubbles; 2) In-kernel .loom source-region probes using RDNA3.5 "
        "s_sendmsg_rtn_b32 (MSG_RTN_GET_REALTIME) / s_getreg_b32 (HW_REG_SHADER_CYCLES) "
        "with <= 2 VGPR delta and 0% prod overhead."
    ),
}


# ---------------------------------------------------------------------------
# HAL trace loader (supports NC16_HAL_PROFILE_JSON v1 AND text NC16_HAL_PROFILE=1)
# ---------------------------------------------------------------------------

def parse_hal_trace(path: str) -> Dict:
    """Load GPU HAL trace from either nc16.hal.profile.v1 JSON or stderr text log."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()

    s = text.strip()
    if s.startswith("{"):
        doc = json.loads(s)
        if doc.get("schema") == "nc16.hal.profile.v1":
            summ = doc.get("summary") or {}
            span = float(summ.get("gpu_span_ms") or 0.0)
            intra = float(summ.get("intra_cb_bubble_ms") or 0.0)
            inter = float(summ.get("inter_cb_bubble_ms") or 0.0)
            return {
                "format": "nc16.hal.profile.v1",
                "ts_freq_hz": int(doc.get("ts_freq_hz") or 100_000_000),
                "dropped_events": int(doc.get("dropped_events") or 0),
                "timeline": {
                    "total_submissions": int(summ.get("total_submissions") or 0),
                    "total_dispatches": int(summ.get("total_dispatches") or 0),
                    "gpu_span_ms": round(span, 4),
                    "gpu_busy_ms": round(float(summ.get("gpu_busy_ms") or 0.0), 4),
                    "sum_dispatches_ms": round(float(summ.get("sum_dispatches_ms") or 0.0), 4),
                    "intra_cb_bubble_ms": round(intra, 4),
                    "inter_cb_bubble_ms": round(inter, 4),
                    "total_bubble_ms": round(intra + inter, 4),
                    "bubble_pct": round(100.0 * (intra + inter) / span, 2) if span > 0 else 0.0,
                    "overlap_ms": round(float(summ.get("overlap_ms") or 0.0), 4),
                    "host_submit_ms": round(float(summ.get("host_submit_ms") or 0.0), 4),
                    "host_wait_ms": round(float(summ.get("host_wait_ms") or 0.0), 4),
                    "top_gaps": doc.get("top_gaps") or [],
                },
                "kernels": doc.get("kernels") or [],
                "submissions": doc.get("submissions") or [],
            }
        # Support raw list of dispatch records for offline tests / custom harnesses
        if "dispatches" in doc:
            return analyze_dispatch_records(
                doc["dispatches"], int(doc.get("ts_freq_hz") or 100_000_000)
            )

    # Fallback: parse legacy NC16_HAL_PROFILE=1 text log
    if lkc is not None:
        parsed = lkc.parse_hal_profile(text)
    else:
        parsed = _parse_hal_text_fallback(text)

    span_d = parsed.get("span") or {}
    span_ms = float(span_d.get("span_ms_tok") or 0.0)
    sum_ms = float(span_d.get("sum_ms_tok") or 0.0)
    gaps_ms = float(span_d.get("gaps_ms_tok") or max(0.0, span_ms - sum_ms))
    tot_for_pct = sum_ms if sum_ms > 0 else span_ms
    kernels = []
    for r in parsed.get("rows") or []:
        ms = float(r["ms_tok"])
        kernels.append({
            "kernel": r["kernel"],
            "grid": [int(r["grid_x"]), int(r["grid_y"]), 1],
            "dispatches": r["n_per_tok"],
            "total_ms": round(ms, 4),
            "pct_dispatches": round(100.0 * ms / tot_for_pct, 2) if tot_for_pct > 0 else 0.0,
            "avg_us": float(r["avg_us"]),
            "max_us": float(r["max_us"]),
        })
    kernels.sort(key=lambda k: k["total_ms"], reverse=True)
    return {
        "format": "nc16.hal.profile.text",
        "ts_freq_hz": int((parsed.get("header") or {}).get("freq_hz") or 100_000_000),
        "dropped_events": 0,
        "timeline": {
            "total_submissions": 1,
            "total_dispatches": sum(k["dispatches"] for k in kernels),
            "gpu_span_ms": round(span_ms, 4),
            "gpu_busy_ms": round(min(span_ms, sum_ms), 4),
            "sum_dispatches_ms": round(sum_ms, 4),
            "intra_cb_bubble_ms": round(max(0.0, gaps_ms), 4),
            "inter_cb_bubble_ms": 0.0,
            "total_bubble_ms": round(max(0.0, gaps_ms), 4),
            "bubble_pct": round(100.0 * max(0.0, gaps_ms) / span_ms, 2) if span_ms > 0 else 0.0,
            "overlap_ms": round(max(0.0, sum_ms - span_ms), 4),
            "host_submit_ms": 0.0,
            "host_wait_ms": 0.0,
            "top_gaps": [],
        },
        "kernels": kernels,
        "submissions": [],
    }


def _parse_hal_text_fallback(text: str) -> Dict:
    head_re = re.compile(r"=== NC16_HAL_PROFILE \(freq=(\d+) Hz,(.*?)\) ===")
    span_re = re.compile(
        r"Span \(last_end - first_start\):\s*([\d.]+) ms/tok \| "
        r"Sum\(dispatches\):\s*([\d.]+) ms/tok \| Gaps/barriers:\s*([\d.]+) ms/tok"
    )
    row_re = re.compile(
        r"^\s+(\S+)\s+\[(\d+)x(\d+)\]\s+n=\s*([\d.]+)\s+([\d.]+) ms/tok\s+"
        r"avg=\s*([\d.]+) us\s+max=\s*([\d.]+) us\s*$"
    )
    header, span, rows = None, None, []
    for ln in text.splitlines():
        m = head_re.search(ln)
        if m and header is None:
            header = {"freq_hz": int(m.group(1)), "params": m.group(2).strip()}
            continue
        m = span_re.search(ln)
        if m and span is None:
            span = {
                "span_ms_tok": float(m.group(1)),
                "sum_ms_tok": float(m.group(2)),
                "gaps_ms_tok": float(m.group(3)),
            }
            continue
        m = row_re.match(ln)
        if m:
            rows.append({
                "kernel": m.group(1),
                "grid_x": int(m.group(2)),
                "grid_y": int(m.group(3)),
                "n_per_tok": float(m.group(4)),
                "ms_tok": float(m.group(5)),
                "avg_us": float(m.group(6)),
                "max_us": float(m.group(7)),
            })
    return {"header": header, "span": span, "rows": rows}


def analyze_dispatch_records(dispatches: Sequence[Dict], ts_freq_hz: int = 100_000_000) -> Dict:
    """Pure-Python equivalent of C++ ComputeTimelineStatsFromRecords for AQL events.

    Each dispatch dict: {submission_id, kernel, grid: [gx,gy,gz], start_tick, end_tick}.
    Computes exact interval-union busy time, intra-CB bubbles, inter-CB bubbles,
    async overlap, and top gaps.
    """
    if not dispatches or ts_freq_hz <= 0:
        return {
            "format": "dispatch_records",
            "ts_freq_hz": ts_freq_hz,
            "dropped_events": 0,
            "timeline": {
                "total_submissions": 0,
                "total_dispatches": 0,
                "gpu_span_ms": 0.0,
                "gpu_busy_ms": 0.0,
                "sum_dispatches_ms": 0.0,
                "intra_cb_bubble_ms": 0.0,
                "inter_cb_bubble_ms": 0.0,
                "total_bubble_ms": 0.0,
                "bubble_pct": 0.0,
                "overlap_ms": 0.0,
                "host_submit_ms": 0.0,
                "host_wait_ms": 0.0,
                "top_gaps": [],
            },
            "kernels": [],
            "submissions": [],
        }

    tick_to_ms = 1000.0 / float(ts_freq_hz)
    tick_to_us = tick_to_ms * 1000.0

    by_sub: Dict[int, List[Dict]] = {}
    kagg: Dict[Tuple[str, Tuple[int, int, int]], Dict] = {}
    for d in dispatches:
        s, e = int(d["start_tick"]), int(d["end_tick"])
        if e < s:
            continue
        sub_id = int(d.get("submission_id", 1))
        by_sub.setdefault(sub_id, []).append(d)
        grid = tuple(int(x) for x in (d.get("grid") or [1, 1, 1]))
        if len(grid) == 2:
            grid = (grid[0], grid[1], 1)
        kk = (str(d.get("kernel", "unknown")), grid)
        dms = (e - s) * tick_to_ms
        dus = dms * 1000.0
        a = kagg.setdefault(kk, {"count": 0, "total_ms": 0.0, "min_us": 1e30, "max_us": 0.0})
        a["count"] += 1
        a["total_ms"] += dms
        a["min_us"] = min(a["min_us"], dus)
        a["max_us"] = max(a["max_us"], dus)

    subs = []
    gaps = []
    sub_endpoints: Dict[int, Tuple[str, str]] = {}
    total_busy_ticks = 0
    total_sum_ticks = 0
    total_intra_ticks = 0
    total_overlap_ticks = 0
    global_min = None
    global_max = 0

    for sub_id, evs in by_sub.items():
        evs_sorted = sorted(evs, key=lambda x: (int(x["start_tick"]), int(x["end_tick"])))
        sub_endpoints[sub_id] = (str(evs_sorted[0].get("kernel", "?")), str(evs_sorted[-1].get("kernel", "?")))

        cur_s = int(evs_sorted[0]["start_tick"])
        cur_e = int(evs_sorted[0]["end_tick"])
        frontier_nm = str(evs_sorted[0].get("kernel", "?"))
        sub_union = 0
        sub_sum = cur_e - cur_s
        for ev in evs_sorted[1:]:
            st, en = int(ev["start_tick"]), int(ev["end_tick"])
            nm = str(ev.get("kernel", "?"))
            sub_sum += (en - st)
            if st <= cur_e:
                if en >= cur_e:
                    cur_e = en
                    frontier_nm = nm
            else:
                gaps.append({
                    "kind": "intra_cb",
                    "submission_id": sub_id,
                    "prev_kernel": frontier_nm,
                    "next_kernel": nm,
                    "gap_us": round((st - cur_e) * tick_to_us, 3),
                    "start_tick": cur_e,
                    "end_tick": st,
                })
                sub_union += (cur_e - cur_s)
                cur_s, cur_e = st, en
                frontier_nm = nm
        sub_union += (cur_e - cur_s)

        sub_min = int(evs_sorted[0]["start_tick"])
        sub_max = cur_e
        sub_span = sub_max - sub_min
        sub_bubble = max(0, sub_span - sub_union)
        sub_overlap = max(0, sub_sum - sub_union)

        global_min = sub_min if global_min is None else min(global_min, sub_min)
        global_max = max(global_max, sub_max)
        total_busy_ticks += sub_union
        total_sum_ticks += sub_sum
        total_intra_ticks += sub_bubble
        total_overlap_ticks += sub_overlap
        subs.append({
            "submission_id": sub_id,
            "dispatches": len(evs_sorted),
            "min_start": sub_min,
            "max_end": sub_max,
            "span_ms": round(sub_span * tick_to_ms, 6),
            "busy_ms": round(sub_union * tick_to_ms, 6),
            "sum_ms": round(sub_sum * tick_to_ms, 6),
            "bubble_ms": round(sub_bubble * tick_to_ms, 6),
            "overlap_ms": round(sub_overlap * tick_to_ms, 6),
            "gap_before_ms": 0.0,
        })

    subs.sort(key=lambda x: (x["min_start"], x["submission_id"]))
    inter_ticks = 0
    if subs:
        frontier_end = subs[0]["max_end"]
        frontier_sub = subs[0]["submission_id"]
        for sb in subs[1:]:
            if sb["min_start"] > frontier_end:
                g = sb["min_start"] - frontier_end
                inter_ticks += g
                sb["gap_before_ms"] = round(g * tick_to_ms, 6)
                gaps.append({
                    "kind": "inter_cb",
                    "submission_id": sb["submission_id"],
                    "prev_kernel": sub_endpoints[frontier_sub][1],
                    "next_kernel": sub_endpoints[sb["submission_id"]][0],
                    "gap_us": round(g * tick_to_us, 3),
                    "start_tick": frontier_end,
                    "end_tick": sb["min_start"],
                })
            if sb["max_end"] >= frontier_end:
                frontier_end = sb["max_end"]
                frontier_sub = sb["submission_id"]

    gaps.sort(key=lambda g: g["gap_us"], reverse=True)
    gpu_span_ms = ((global_max - global_min) * tick_to_ms) if global_min is not None else 0.0
    intra_ms = total_intra_ticks * tick_to_ms
    inter_ms = inter_ticks * tick_to_ms
    sum_ms = total_sum_ticks * tick_to_ms

    kernels = []
    for (nm, grid), ka in sorted(kagg.items(), key=lambda kv: kv[1]["total_ms"], reverse=True):
        cnt = ka["count"]
        tot_ms = ka["total_ms"]
        kernels.append({
            "kernel": nm,
            "grid": list(grid),
            "dispatches": cnt,
            "total_ms": round(tot_ms, 6),
            "pct_dispatches": round(100.0 * tot_ms / sum_ms, 2) if sum_ms > 0 else 0.0,
            "avg_us": round(tot_ms * 1000.0 / cnt, 3) if cnt else 0.0,
            "min_us": round(ka["min_us"], 3) if cnt else 0.0,
            "max_us": round(ka["max_us"], 3) if cnt else 0.0,
        })

    return {
        "format": "dispatch_records",
        "ts_freq_hz": ts_freq_hz,
        "dropped_events": 0,
        "timeline": {
            "total_submissions": len(subs),
            "total_dispatches": sum(s["dispatches"] for s in subs),
            "gpu_span_ms": round(gpu_span_ms, 6),
            "gpu_busy_ms": round(total_busy_ticks * tick_to_ms, 6),
            "sum_dispatches_ms": round(sum_ms, 6),
            "intra_cb_bubble_ms": round(intra_ms, 6),
            "inter_cb_bubble_ms": round(inter_ms, 6),
            "total_bubble_ms": round(intra_ms + inter_ms, 6),
            "bubble_pct": round(100.0 * (intra_ms + inter_ms) / gpu_span_ms, 2) if gpu_span_ms > 0 else 0.0,
            "overlap_ms": round(total_overlap_ticks * tick_to_ms, 6),
            "host_submit_ms": 0.0,
            "host_wait_ms": 0.0,
            "top_gaps": gaps[:20],
        },
        "kernels": kernels,
        "submissions": subs,
    }


# ---------------------------------------------------------------------------
# Static compile-report loader (GPU + NPU)
# ---------------------------------------------------------------------------

def _load_static_entries(
    source_path: Optional[str],
    report_path: Optional[str],
    target: str,
    loom_bin: str = lp.LOOM_BIN_DEFAULT,
) -> Dict:
    """Compile .loom (CPU-only) or load existing report.json -> static metadata."""
    rep: Optional[Dict] = None
    if report_path:
        if lkc is not None:
            rep, _ = lkc.load_report(report_path)
        else:
            with open(report_path, "r", encoding="utf-8") as f:
                rep = json.load(f)
    elif source_path and source_path.endswith(".loom"):
        with tempfile.TemporaryDirectory(prefix="loom_prof_comp_") as td:
            out_art = os.path.join(td, "out.bin")
            out_rep = os.path.join(td, "report.json")
            fmt = "amdgpu-hsaco" if target.startswith("amdgpu") else "amd-xdna-elf"
            cmd = [
                os.path.join(loom_bin, "loom-compile"),
                source_path,
                f"--target={target}",
                "--compile-report=summary",
                f"--compile-report-output={out_rep}",
                f"--output={out_art}",
            ]
            if target.startswith("amdgpu"):
                cmd.append(f"--format={fmt}")
            rc, _, err = lp._run_cmd(cmd)
            if rc != 0:
                return {"compile_error": err.strip()[-500:], "entries": {}, "pipeline_plans": []}
            if lkc is not None:
                rep, _ = lkc.load_report(out_rep)
            else:
                with open(out_rep, "r", encoding="utf-8") as f:
                    rep = json.load(f)

    if not rep:
        return {"entries": {}, "pipeline_plans": []}

    entries: Dict[str, Dict] = {}
    constraints = (rep.get("residency_constraints") or {}).get("rows") or []
    for e in (rep.get("entries") or {}).get("rows") or []:
        fn = e.get("function", "unknown")
        tr = e.get("target_resources") or {}
        mix = e.get("static_instruction_mix") or {}
        instr = int(e.get("instruction_count") or 0)
        coissued = int(e.get("coissued_instruction_count") or 0)
        occ = lkc.entry_occupancy(e, constraints) if (lkc is not None and constraints) else {}
        entries[fn] = {
            "function": fn,
            "vgpr": (tr.get("vector") or {}).get("final", {}).get("register_count"),
            "sgpr": (tr.get("scalar") or {}).get("final", {}).get("register_count"),
            "lds_bytes": e.get("local_memory_bytes"),
            "private_bytes": e.get("private_memory_bytes"),
            "waves_per_simd": tr.get("resident_subgroups_per_simd"),
            "max_waves_per_simd": tr.get("max_subgroups_per_simd"),
            "occupancy_pct": tr.get("occupancy_percent"),
            "limiting_resource": tr.get("limiting_resource"),
            "spills": int(e.get("allocation_spill_count") or 0),
            "hazards": int(e.get("schedule_hazard_gap_count") or 0),
            "instruction_count": instr,
            "coissued_instruction_count": coissued,
            "vliw_pack_ratio": round(coissued / instr, 3) if instr else None,
            "code_bytes": e.get("code_byte_count"),
            "matrix_count": mix.get("matrix_count"),
            "vector_alu_count": mix.get("vector_alu_count"),
            "scalar_alu_count": mix.get("scalar_alu_count"),
            "global_load_count": mix.get("global_load_count"),
            "global_store_count": mix.get("global_store_count"),
            "local_memory_count": mix.get("local_memory_count"),
            "cliff_resources": occ.get("resources") if occ else None,
        }

    npu_plans = lkc.npu_card(rep).get("pipeline_plans") if (lkc is not None and rep.get("pipeline_plans")) else []
    return {"entries": entries, "pipeline_plans": npu_plans}


def _load_bytes_map(path: Optional[str]) -> Dict[str, float]:
    if not path:
        return {}
    if lkc is not None:
        return lkc.load_bytes_json(path)
    with open(path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    if isinstance(doc, dict) and "kernels" in doc:
        doc = doc["kernels"]
    out: Dict[str, float] = {}
    if isinstance(doc, dict):
        for k, v in doc.items():
            out[k] = float(v["bytes_per_tok"] if isinstance(v, dict) else v)
    return out


# ---------------------------------------------------------------------------
# Unified card builders (GPU & NPU)
# ---------------------------------------------------------------------------

def build_gpu_card(
    source_path: Optional[str] = None,
    report_path: Optional[str] = None,
    hal_trace_path: Optional[str] = None,
    probe_dump_path: Optional[str] = None,
    probe_map_path: Optional[str] = None,
    bytes_json_path: Optional[str] = None,
    dram_floor_gbps: float = GFX1151_DRAM_FLOOR_GBPS,
    loom_bin: str = lp.LOOM_BIN_DEFAULT,
) -> Dict:
    static = _load_static_entries(source_path, report_path, lp.GPU_TARGET_DEFAULT, loom_bin=loom_bin)
    static_entries = static.get("entries") or {}
    bytes_map = _load_bytes_map(bytes_json_path)

    trace = parse_hal_trace(hal_trace_path) if hal_trace_path else None
    timeline = trace["timeline"] if trace else None

    # Merge runtime kernel timings with static resource facts + roofline
    kernels: List[Dict] = []
    seen_kernels = set()
    if trace:
        for kr in trace["kernels"]:
            nm = kr["kernel"]
            seen_kernels.add(nm)
            st = static_entries.get(nm) or {}
            ms = float(kr["total_ms"])
            bpt = bytes_map.get(nm)
            gbps = (bpt / (ms * 1e-3) / 1e9) if (bpt and ms > 0) else None
            pct_floor = (100.0 * gbps / dram_floor_gbps) if (gbps is not None and dram_floor_gbps > 0) else None
            kernels.append({
                "kernel": nm,
                "grid": kr.get("grid"),
                "dispatches": kr.get("dispatches"),
                "total_ms": round(ms, 4),
                "pct_total": kr.get("pct_dispatches"),
                "avg_us": kr.get("avg_us"),
                "max_us": kr.get("max_us"),
                "bytes_per_tok": bpt,
                "achieved_gbps": round(gbps, 2) if gbps is not None else None,
                "pct_dram_floor": round(pct_floor, 1) if pct_floor is not None else None,
                "vgpr": st.get("vgpr"),
                "sgpr": st.get("sgpr"),
                "lds_bytes": st.get("lds_bytes"),
                "waves_per_simd": st.get("waves_per_simd"),
                "occupancy_pct": st.get("occupancy_pct"),
                "limiting_resource": st.get("limiting_resource"),
                "spills": st.get("spills"),
                "hazards": st.get("hazards"),
            })

    for nm, st in static_entries.items():
        if nm in seen_kernels:
            continue
        kernels.append({
            "kernel": nm,
            "grid": None,
            "dispatches": None,
            "total_ms": None,
            "pct_total": None,
            "avg_us": None,
            "max_us": None,
            "bytes_per_tok": bytes_map.get(nm),
            "achieved_gbps": None,
            "pct_dram_floor": None,
            "vgpr": st.get("vgpr"),
            "sgpr": st.get("sgpr"),
            "lds_bytes": st.get("lds_bytes"),
            "waves_per_simd": st.get("waves_per_simd"),
            "occupancy_pct": st.get("occupancy_pct"),
            "limiting_resource": st.get("limiting_resource"),
            "spills": st.get("spills"),
            "hazards": st.get("hazards"),
        })

    # Parse in-kernel clock probe dump if provided
    hotspots: List[Dict] = []
    probe_meta = None
    if probe_dump_path:
        pmap = None
        if probe_map_path:
            with open(probe_map_path, "r", encoding="utf-8") as f:
                pmap = json.load(f)
        with open(probe_dump_path, "rb") as f:
            raw = f.read()
        if raw.lstrip().startswith(b"{"):
            pd = json.loads(raw.decode("utf-8"))
        else:
            pd = lp.parse_probe_buffer(raw, pmap)
        probe_meta = {
            "clock_mode": pd.get("clock_mode"),
            "clock_freq_hz": pd.get("clock_freq_hz"),
            "num_regions": pd.get("num_regions"),
            "total_ticks": pd.get("total_ticks"),
        }
        for reg in pd.get("regions") or []:
            hotspots.append({
                "id": f"region:{reg['kernel']}:{reg['name']}",
                "kernel": reg["kernel"],
                "name": reg["name"],
                "file": reg.get("file", source_path or ""),
                "start_line": reg.get("start_line"),
                "end_line": reg.get("end_line"),
                "gen_file": None,
                "gen_line": None,
                "pct_cycles": reg.get("pct_cycles", 0.0),
                "total_ticks": reg.get("total_ticks", 0),
                "avg_ticks": reg.get("avg_ticks"),
                "avg_us": reg.get("avg_us"),
                "avg_cycles": reg.get("avg_cycles"),
                "sample_count": reg.get("sample_count", 0),
                "stall_class": "region_clock",
                "detail": (
                    f"{reg.get('avg_us')} us/wg"
                    if reg.get("avg_us") is not None
                    else f"{reg.get('avg_ticks')} cyc/wg"
                ),
            })

    return {
        "schema": "loom.prof.v1",
        "target": "gfx1151",
        "source": source_path or report_path or hal_trace_path or probe_dump_path,
        "ceilings": {
            "cus": GFX1151_CUS,
            "simds": GFX1151_SIMDS,
            "dram_floor_gbps": dram_floor_gbps,
            "dram_nominal_gbps": 256.0,
        },
        "timeline": timeline,
        "kernels": kernels,
        "hotspots": hotspots,
        "probe_meta": probe_meta,
        "stall_breakdown": {},
        "compile_error": static.get("compile_error"),
        "sqtt_status": SQTT_STATUS_REPORT,
    }


def build_npu_card(
    source_path: Optional[str] = None,
    report_path: Optional[str] = None,
    psamp_path: Optional[str] = None,
    pmap_path: Optional[str] = None,
    exec_ms: Optional[float] = None,
    flops: Optional[float] = None,
    bytes_transferred: Optional[float] = None,
    sparse_2_4: bool = False,
    rw_mode: str = "rw",
    h_clock_mhz: Optional[float] = None,
    live_clock: bool = False,
    loom_bin: str = lp.LOOM_BIN_DEFAULT,
) -> Dict:
    npu_target = "amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11"
    static = _load_static_entries(source_path, report_path, npu_target, loom_bin=loom_bin)
    static_entries = static.get("entries") or {}
    source_info = lnp.analyze_npu_loom_source(source_path) if (source_path and source_path.endswith(".loom")) else None

    clock_meta = None
    if live_clock:
        clock_meta = lnp.query_xdna_clock_metadata()
        if h_clock_mhz is None and clock_meta.get("h_clock_mhz"):
            h_clock_mhz = float(clock_meta["h_clock_mhz"])

    psamp_data = None
    if psamp_path:
        with open(psamp_path, "r", encoding="utf-8", errors="replace") as f:
            psamp_data = lnp.parse_psamp(f.read())
        if h_clock_mhz is None and psamp_data.get("h_clock_mhz"):
            h_clock_mhz = float(psamp_data["h_clock_mhz"])

    eff_clock_mhz = h_clock_mhz if h_clock_mhz is not None else lnp.XDNA2_DEFAULT_H_CLOCK_MHZ

    pmap_entries = []
    if pmap_path:
        with open(pmap_path, "r", encoding="utf-8", errors="replace") as f:
            pmap_entries = lnp.parse_pmap(f.read())

    hotspots = (
        lnp.correlate_psamp_pmap(
            psamp_data, pmap_entries, source_file=source_path or "",
            total_exec_ms=exec_ms, h_clock_mhz=eff_clock_mhz,
        )
        if psamp_data
        else []
    )

    roof = (
        lnp.compute_xdna2_roofline(
            exec_ms, flops=flops, bytes_transferred=bytes_transferred,
            sparse_2_4=sparse_2_4, rw_mode=rw_mode, h_clock_mhz=eff_clock_mhz,
        )
        if exec_ms is not None and exec_ms > 0
        else None
    )

    kernels = []
    for nm, st in static_entries.items():
        kernels.append({
            "kernel": nm,
            "grid": [lnp.XDNA2_TILES_DEFAULT, 1, 1],
            "dispatches": 1 if exec_ms is not None else None,
            "total_ms": round(exec_ms, 4) if exec_ms is not None else None,
            "pct_total": 100.0 if (exec_ms is not None and len(static_entries) == 1) else None,
            "avg_us": round(exec_ms * 1000.0, 2) if exec_ms is not None else None,
            "max_us": None,
            "achieved_tflops": roof["achieved_tflops"] if roof else None,
            "pct_compute_peak": roof["pct_compute_peak"] if roof else None,
            "achieved_gbps": roof["achieved_gbps"] if roof else None,
            "pct_dram_floor": roof["pct_dram_floor"] if roof else None,
            "lds_bytes": st.get("lds_bytes"),
            "spills": st.get("spills"),
            "hazards": st.get("hazards"),
            "vliw_pack_ratio": st.get("vliw_pack_ratio"),
            "instruction_count": st.get("instruction_count"),
            "matrix_count": st.get("matrix_count"),
        })
    if not kernels and exec_ms is not None:
        kernels.append({
            "kernel": os.path.basename(source_path or psamp_path or "xdna2_kernel"),
            "grid": [lnp.XDNA2_TILES_DEFAULT, 1, 1],
            "dispatches": 1,
            "total_ms": round(exec_ms, 4),
            "pct_total": 100.0,
            "avg_us": round(exec_ms * 1000.0, 2),
            "achieved_tflops": roof["achieved_tflops"] if roof else None,
            "pct_compute_peak": roof["pct_compute_peak"] if roof else None,
            "achieved_gbps": roof["achieved_gbps"] if roof else None,
            "pct_dram_floor": roof["pct_dram_floor"] if roof else None,
            "spills": 0,
            "hazards": 0,
        })

    return {
        "schema": "loom.prof.v1",
        "target": "xdna2",
        "source": source_path or report_path or psamp_path,
        "ceilings": {
            "tiles": lnp.XDNA2_TILES_DEFAULT,
            "h_clock_mhz": eff_clock_mhz,
            "dense_tflops_peak": lnp.XDNA2_DENSE_TFLOPS_PEAK,
            "sparse_tflops_peak": lnp.XDNA2_SPARSE_TFLOPS_PEAK,
            "dram_floor_gbps": lnp.XDNA2_DRAM_READ_GBPS if rw_mode == "read" else lnp.XDNA2_DRAM_RW_GBPS,
            "bank_bytes": lnp.AIE2P_BANK_BYTES,
        },
        "clock_metadata": clock_meta,
        "external_tools": lnp.detect_external_npu_tools(),
        "timeline": {
            "total_submissions": 1 if exec_ms is not None else 0,
            "total_dispatches": 1 if exec_ms is not None else 0,
            "gpu_span_ms": round(exec_ms, 4) if exec_ms is not None else 0.0,
            "gpu_busy_ms": round(exec_ms, 4) if exec_ms is not None else 0.0,
            "intra_cb_bubble_ms": 0.0,
            "inter_cb_bubble_ms": 0.0,
            "total_bubble_ms": 0.0,
            "bubble_pct": 0.0,
            "top_gaps": [],
        } if exec_ms is not None else None,
        "kernels": kernels,
        "hotspots": hotspots,
        "stall_breakdown": psamp_data["stall_pct"] if psamp_data else {},
        "pipeline_plans": static.get("pipeline_plans") or [],
        "source_summary": source_info,
        "roofline": roof,
        "compile_error": static.get("compile_error"),
    }


# ---------------------------------------------------------------------------
# --diff engine (baseline.json vs candidate.json)
# ---------------------------------------------------------------------------

def diff_profiles(base: Dict, cand: Dict, noise_pct: float = 1.5) -> Dict:
    """Compare two loom.prof.v1 cards across kernels, bubbles, and hotspots."""
    # 1. Timeline / bubble delta
    bt = base.get("timeline") or {}
    ct = cand.get("timeline") or {}
    timeline_delta = {}
    for k in ("gpu_span_ms", "gpu_busy_ms", "sum_dispatches_ms", "intra_cb_bubble_ms",
              "inter_cb_bubble_ms", "total_bubble_ms", "bubble_pct"):
        bv, cv = bt.get(k), ct.get(k)
        if bv is not None and cv is not None:
            d = round(cv - bv, 4)
            pct = round(100.0 * d / bv, 2) if bv else None
            timeline_delta[k] = {"base": bv, "cand": cv, "delta": d, "pct": pct}

    # 2. Per-kernel delta
    b_map = {k["kernel"]: k for k in (base.get("kernels") or [])}
    c_map = {k["kernel"]: k for k in (cand.get("kernels") or [])}
    all_k = list(dict.fromkeys(list(b_map.keys()) + list(c_map.keys())))
    kernel_deltas = []
    for nm in all_k:
        bk, ck = b_map.get(nm), c_map.get(nm)
        if bk and not ck:
            kernel_deltas.append({"kernel": nm, "status": "removed", "base_ms": bk.get("total_ms")})
            continue
        if ck and not bk:
            kernel_deltas.append({"kernel": nm, "status": "added", "cand_ms": ck.get("total_ms")})
            continue
        row: Dict = {"kernel": nm, "status": "common"}
        for metric in ("total_ms", "achieved_gbps", "achieved_tflops", "vgpr", "sgpr",
                       "lds_bytes", "waves_per_simd", "spills", "hazards", "vliw_pack_ratio"):
            bv, cv = bk.get(metric), ck.get(metric)
            if bv is not None or cv is not None:
                delta = round(cv - bv, 4) if (bv is not None and cv is not None) else None
                pct = round(100.0 * delta / bv, 2) if (delta is not None and bv) else None
                row[metric] = {"base": bv, "cand": cv, "delta": delta, "pct": pct}
        kernel_deltas.append(row)

    # Sort by absolute ms delta desc
    kernel_deltas.sort(
        key=lambda r: abs(((r.get("total_ms") or {}).get("delta") or 0.0)),
        reverse=True,
    )

    # 3. Per-region / per-PC hotspot delta (keyed by id or file:start_line:name)
    def _hkey(h: Dict) -> str:
        if h.get("id"):
            return str(h["id"])
        return f"{h.get('kernel','')}:{h.get('file','')}:{h.get('start_line')}:{h.get('name','')}"

    bh_map = {_hkey(h): h for h in (base.get("hotspots") or [])}
    ch_map = {_hkey(h): h for h in (cand.get("hotspots") or [])}
    hotspot_deltas = []
    for hk in dict.fromkeys(list(bh_map.keys()) + list(ch_map.keys())):
        bh, ch = bh_map.get(hk), ch_map.get(hk)
        ref = ch or bh
        bticks = bh.get("total_ticks") if bh else 0
        cticks = ch.get("total_ticks") if ch else 0
        dticks = cticks - bticks
        pct_ticks = round(100.0 * dticks / bticks, 2) if bticks else None
        bpct = bh.get("pct_cycles", 0.0) if bh else 0.0
        cpct = ch.get("pct_cycles", 0.0) if ch else 0.0
        bus = bh.get("avg_us") if bh else None
        cus = ch.get("avg_us") if ch else None
        hotspot_deltas.append({
            "id": hk,
            "kernel": ref.get("kernel"),
            "name": ref.get("name"),
            "file": ref.get("file"),
            "start_line": ref.get("start_line"),
            "end_line": ref.get("end_line"),
            "gen_file": ref.get("gen_file"),
            "gen_line": ref.get("gen_line"),
            "stall_class": ref.get("stall_class"),
            "base_pct": bpct,
            "cand_pct": cpct,
            "delta_pct_pts": round(cpct - bpct, 2),
            "base_ticks": bticks,
            "cand_ticks": cticks,
            "delta_ticks": dticks,
            "delta_ticks_pct": pct_ticks,
            "base_avg_us": bus,
            "cand_avg_us": cus,
            "delta_avg_us": round(cus - bus, 4) if (bus is not None and cus is not None) else None,
        })
    hotspot_deltas.sort(key=lambda h: abs(h["delta_ticks"]), reverse=True)

    # 4. Stall class delta
    bs = base.get("stall_breakdown") or {}
    cs = cand.get("stall_breakdown") or {}
    stall_deltas = {}
    for st in sorted(set(bs) | set(cs)):
        bv, cv = float(bs.get(st, 0.0)), float(cs.get(st, 0.0))
        stall_deltas[st] = {"base_pct": bv, "cand_pct": cv, "delta_pct_pts": round(cv - bv, 2)}

    # 5. Verdict & root-cause summary
    primary_delta_pct = None
    if "gpu_span_ms" in timeline_delta and timeline_delta["gpu_span_ms"]["pct"] is not None:
        primary_delta_pct = timeline_delta["gpu_span_ms"]["pct"]
    elif kernel_deltas and (kernel_deltas[0].get("total_ms") or {}).get("pct") is not None:
        primary_delta_pct = kernel_deltas[0]["total_ms"]["pct"]
    elif hotspot_deltas and hotspot_deltas[0]["delta_ticks_pct"] is not None:
        b_tot = sum(h["base_ticks"] for h in hotspot_deltas)
        c_tot = sum(h["cand_ticks"] for h in hotspot_deltas)
        if b_tot > 0:
            primary_delta_pct = round(100.0 * (c_tot - b_tot) / b_tot, 2)

    if primary_delta_pct is None:
        verdict = "STATIC_ONLY"
    elif primary_delta_pct <= -noise_pct:
        verdict = "IMPROVED"
    elif primary_delta_pct >= noise_pct:
        verdict = "REGRESSED"
    else:
        verdict = "NOISE"

    reasons = []
    for kd in kernel_deltas[:3]:
        tm = kd.get("total_ms") or {}
        if tm.get("delta") is not None and abs(tm["delta"]) > 1e-4:
            sign = "+" if tm["delta"] > 0 else ""
            extra = []
            vd = (kd.get("vgpr") or {}).get("delta")
            if vd:
                extra.append(f"vgpr {vd:+d}")
            wd = (kd.get("waves_per_simd") or {}).get("delta")
            if wd:
                extra.append(f"waves/simd {wd:+d}")
            gd = (kd.get("achieved_gbps") or {}).get("delta")
            if gd is not None and abs(gd) >= 0.5:
                extra.append(f"{gd:+.1f} GB/s")
            sp = (kd.get("spills") or {}).get("delta")
            if sp:
                extra.append(f"spills {sp:+d}")
            suffix = f" ({', '.join(extra)})" if extra else ""
            reasons.append(f"kernel {kd['kernel']}: {sign}{tm['delta']:.3f} ms ({tm.get('pct'):+.1f}%){suffix}")

    bd = timeline_delta.get("total_bubble_ms")
    if bd and abs(bd["delta"]) >= 0.05:
        reasons.append(f"queue bubbles: {bd['base']:.3f} -> {bd['cand']:.3f} ms ({bd['delta']:+.3f} ms)")

    for hd in hotspot_deltas[:2]:
        if hd["delta_ticks"] != 0 and hd["delta_ticks_pct"] is not None:
            loc = f"L{hd['start_line']}" if hd.get("start_line") else hd["name"]
            reasons.append(
                f"region {loc} ({hd['name']}, {hd['stall_class']}): "
                f"{hd['base_pct']:.1f}% -> {hd['cand_pct']:.1f}% ({hd['delta_ticks_pct']:+.1f}% ticks)"
            )

    return {
        "schema": "loom.prof.diff.v1",
        "target": cand.get("target") or base.get("target"),
        "verdict": verdict,
        "primary_delta_pct": primary_delta_pct,
        "noise_threshold_pct": noise_pct,
        "reasons": reasons,
        "timeline": timeline_delta,
        "kernels": kernel_deltas,
        "hotspots": hotspot_deltas,
        "stalls": stall_deltas,
    }


# ---------------------------------------------------------------------------
# Compact Agent-Readable Terminal Renderers
# ---------------------------------------------------------------------------

def render_card_text(card: Dict, top_n: int = 12) -> str:
    lines: List[str] = []
    target = card.get("target", "unknown")
    ceil = card.get("ceilings") or {}
    lines.append(f"=== LOOM_PROF [{target}] source={card.get('source')} ===")

    if target == "gfx1151":
        lines.append(
            f"ceilings: {ceil.get('cus')} CUs ({ceil.get('simds')} SIMDs) | "
            f"DRAM floor {ceil.get('dram_floor_gbps')} GB/s (nominal {ceil.get('dram_nominal_gbps')} GB/s)"
        )
    else:
        lines.append(
            f"ceilings: {ceil.get('tiles')} tiles @ {ceil.get('h_clock_mhz')} MHz | "
            f"peak {ceil.get('dense_tflops_peak')}/{ceil.get('sparse_tflops_peak')} TF (dense/2:4) | "
            f"DRAM floor {ceil.get('dram_floor_gbps')} GB/s"
        )

    tl = card.get("timeline")
    if tl:
        lines.append(
            f"timeline: span={tl['gpu_span_ms']:.3f} ms | busy={tl['gpu_busy_ms']:.3f} ms | "
            f"bubbles={tl['total_bubble_ms']:.3f} ms ({tl['bubble_pct']:.1f}%: "
            f"intra={tl['intra_cb_bubble_ms']:.3f} ms, inter={tl['inter_cb_bubble_ms']:.3f} ms) | "
            f"subs={tl['total_submissions']} dispatches={tl['total_dispatches']}"
        )
        if tl.get("top_gaps"):
            g0 = tl["top_gaps"][0]
            lines.append(
                f"  largest bubble: [{g0['kind']}] {g0['gap_us']:.1f} us "
                f"({g0['prev_kernel']} -> {g0['next_kernel']}, sub={g0['submission_id']})"
            )

    kernels = card.get("kernels") or []
    if kernels:
        lines.append("top kernels:")
        for k in kernels[:top_n]:
            parts = [f"  {k['kernel']}"]
            if k.get("grid"):
                g = k["grid"]
                parts.append(f"[{g[0]}x{g[1]}]")
            if k.get("total_ms") is not None:
                pct = f" ({k['pct_total']:.1f}%)" if k.get("pct_total") is not None else ""
                parts.append(f"{k['total_ms']:.3f} ms{pct}")
            if k.get("achieved_gbps") is not None:
                parts.append(f"{k['achieved_gbps']:.1f} GB/s ({k['pct_dram_floor']:.1f}% floor)")
            if k.get("achieved_tflops") is not None:
                parts.append(f"{k['achieved_tflops']:.2f} TF ({k['pct_compute_peak']:.1f}% peak)")
            res = []
            if k.get("vgpr") is not None:
                res.append(f"vgpr={k['vgpr']}")
            if k.get("waves_per_simd") is not None:
                res.append(f"occ={k['waves_per_simd']}w")
            if k.get("lds_bytes"):
                res.append(f"lds={k['lds_bytes']}B")
            if k.get("vliw_pack_ratio") is not None:
                res.append(f"vliw={k['vliw_pack_ratio']:.2f}")
            if k.get("spills"):
                res.append(f"SPILLS={k['spills']}")
            if k.get("hazards"):
                res.append(f"HAZARDS={k['hazards']}")
            if res:
                parts.append(" ".join(res))
            lines.append(" | ".join(parts))

    stalls = card.get("stall_breakdown") or {}
    if stalls:
        s_str = ", ".join(f"{k}={v:.1f}%" for k, v in stalls.items())
        lines.append(f"stall breakdown: {s_str}")

    hotspots = card.get("hotspots") or []
    if hotspots:
        lines.append("source/pc hotspots:")
        for h in hotspots[:top_n]:
            fbase = os.path.basename(h.get("file") or "")
            if h.get("start_line") is not None:
                ln = (
                    f"L{h['start_line']}-L{h['end_line']}"
                    if (h.get("end_line") and h["end_line"] != h["start_line"])
                    else f"L{h['start_line']}"
                )
                loc = f"{fbase}:{ln}" if fbase else ln
            else:
                loc = h.get("pc_hex") or h.get("name") or "?"
            gen = (
                f" (gen {os.path.basename(h['gen_file'])}:L{h['gen_line']})"
                if h.get("gen_file") and h.get("gen_line")
                else ""
            )
            us_str = f" {h['avg_us']:.2f} us" if h.get("avg_us") is not None else ""
            lines.append(
                f"  {loc}{gen}: {h['pct_cycles']:5.1f}% cyc{us_str} "
                f"- {h['stall_class']} ({h['name']})"
            )

    if card.get("compile_error"):
        lines.append(f"compile_error: {card['compile_error']}")
    return "\n".join(lines)


def render_diff_text(diff: Dict, base_label: str, cand_label: str) -> str:
    lines = [
        f"=== LOOM_PROF DIFF [{diff.get('target')}] {base_label} -> {cand_label} ===",
        f"verdict: {diff['verdict']} (primary_delta={diff['primary_delta_pct']}% | noise={diff['noise_threshold_pct']}%)",
    ]
    if diff.get("reasons"):
        lines.append("why:")
        for r in diff["reasons"]:
            lines.append(f"  - {r}")

    tl = diff.get("timeline") or {}
    if tl:
        parts = []
        for k in ("gpu_span_ms", "gpu_busy_ms", "intra_cb_bubble_ms", "inter_cb_bubble_ms"):
            if k in tl:
                e = tl[k]
                parts.append(f"{k} {e['base']:.3f}->{e['cand']:.3f} ({e['delta']:+.3f} ms)")
        if parts:
            lines.append("timeline: " + " | ".join(parts))

    if diff.get("kernels"):
        lines.append("kernel deltas:")
        for k in diff["kernels"][:10]:
            if k["status"] != "common":
                lines.append(f"  {k['kernel']}: {k['status']}")
                continue
            parts = [f"  {k['kernel']}"]
            tm = k.get("total_ms")
            if tm and tm["delta"] is not None:
                parts.append(f"ms {tm['base']:.3f}->{tm['cand']:.3f} ({tm['delta']:+.3f}, {tm['pct']:+.1f}%)")
            gb = k.get("achieved_gbps")
            if gb and gb["delta"] is not None:
                parts.append(f"GB/s {gb['base']:.1f}->{gb['cand']:.1f} ({gb['delta']:+.1f})")
            tf = k.get("achieved_tflops")
            if tf and tf["delta"] is not None:
                parts.append(f"TF {tf['base']:.2f}->{tf['cand']:.2f} ({tf['delta']:+.2f})")
            vg = k.get("vgpr")
            if vg and vg["delta"]:
                parts.append(f"vgpr {vg['base']}->{vg['cand']} ({vg['delta']:+d})")
            wv = k.get("waves_per_simd")
            if wv and wv["delta"]:
                parts.append(f"occ {wv['base']}w->{wv['cand']}w ({wv['delta']:+d})")
            lines.append(" | ".join(parts))

    if diff.get("hotspots"):
        lines.append("region/pc deltas:")
        for h in diff["hotspots"][:10]:
            loc = f"L{h['start_line']}" if h.get("start_line") else h["name"]
            dpct = f"{h['delta_ticks_pct']:+.1f}% ticks" if h["delta_ticks_pct"] is not None else "new"
            lines.append(
                f"  {loc} ({h['name']}, {h['stall_class']}): "
                f"{h['base_pct']:.1f}% -> {h['cand_pct']:.1f}% ({dpct})"
            )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def _write_json(path: Optional[str], obj: Dict) -> None:
    if path:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv_list = list(sys.argv[1:] if argv is None else argv)

    # Shorthand: `loom_prof.py --diff base.json cand.json [--json out.json]`
    if "--diff" in argv_list and (not argv_list or argv_list[0] not in ("gpu", "npu", "inject", "strip", "diff", "sqtt-status")):
        idx = argv_list.index("--diff")
        argv_list = ["diff"] + argv_list[:idx] + argv_list[idx + 1:]

    p = argparse.ArgumentParser(
        prog="loom_prof.py",
        description="Unified native Loom profiler for gfx1151 GPU and XDNA2 NPU (zero rocprofv3 PMC, zero HIP).",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # gpu
    pg = sub.add_parser("gpu", help="Profile/analyze gfx1151 GPU kernel + AQL trace + region probes")
    pg.add_argument("source", nargs="?", help="Optional .loom source file (compiled CPU-only)")
    pg.add_argument("--report", help="Existing loom-compile --compile-report JSON")
    pg.add_argument("--hal-trace", help="NC16_HAL_PROFILE_JSON v1 file or NC16_HAL_PROFILE=1 text log")
    pg.add_argument("--probe-dump", help="Binary LOOMPROF scratch dump or JSON probe dump")
    pg.add_argument("--probe-map", help="Sidecar .probe_map.json emitted by `inject`")
    pg.add_argument("--bytes-json", help="Physical bytes/tok JSON for roofline GB/s")
    pg.add_argument("--dram-floor-gbps", type=float, default=GFX1151_DRAM_FLOOR_GBPS)
    pg.add_argument("--loom-bin", default=lp.LOOM_BIN_DEFAULT)
    pg.add_argument("--json", help="Write unified loom.prof.v1 JSON to path")
    pg.add_argument("--json-stdout", action="store_true", help="Print JSON instead of terminal card")

    # npu
    pn = sub.add_parser("npu", help="Profile/analyze XDNA2 AIE2P kernel + psamp/pmap + H-clock")
    pn.add_argument("source", nargs="?", help="Optional AIE2P .loom file")
    pn.add_argument("--report", help="Existing AIE2P loom-compile report JSON")
    pn.add_argument("--psamp", help="XDNA2 psamp PC sample trace (text/CSV/JSON)")
    pn.add_argument("--pmap", help="XDNA2 pmap PC->source/VLIW map (text/JSON)")
    pn.add_argument("--exec-ms", type=float, help="Measured kernel execution time in ms")
    pn.add_argument("--flops", type=float, help="Total FLOPs per dispatch for TF calculation")
    pn.add_argument("--bytes", type=float, help="Total DRAM bytes per dispatch for GB/s calculation")
    pn.add_argument("--sparse", action="store_true", help="Use 2:4 sparse 117.96 TF ceiling")
    pn.add_argument("--rw-mode", choices=("rw", "read"), default="rw")
    pn.add_argument("--h-clock-mhz", type=float, help="Override H-clock MHz (default 1800 or psamp header)")
    pn.add_argument("--live-clock", action="store_true", help="Query live /dev/accel/accel0 clock ioctl")
    pn.add_argument("--loom-bin", default=lp.LOOM_BIN_DEFAULT)
    pn.add_argument("--json", help="Write unified loom.prof.v1 JSON to path")
    pn.add_argument("--json-stdout", action="store_true")

    # inject
    pi = sub.add_parser("inject", help="Inject zero-VGPR-perturbation clock probes into a GPU .loom file")
    pi.add_argument("source", help="Input GPU .loom file")
    pi.add_argument("--out", help="Output instrumented .loom path")
    pi.add_argument("--map-out", help="Output .probe_map.json sidecar path")
    pi.add_argument("--clock", choices=("realtime", "cycles", "both"), default="realtime")
    pi.add_argument("--no-auto-loops", action="store_true", help="Only instrument explicit @loom_prof:region markers")
    pi.add_argument("--kernel", action="append", help="Restrict instrumentation to named kernel(s)")
    pi.add_argument("--verify-isa", action="store_true", help="Compile base+probed on CPU & check VGPR delta <= 2")
    pi.add_argument("--loom-bin", default=lp.LOOM_BIN_DEFAULT)
    pi.add_argument("--json", help="Write injection/ISA verification JSON to path")

    # strip
    ps = sub.add_parser("strip", help="Strip all injected LOOM_PROF markers from a .loom file")
    ps.add_argument("source", help="Instrumented .loom file")
    ps.add_argument("--out", help="Output stripped .loom file (stdout if omitted)")

    # diff
    pd = sub.add_parser("diff", help="Compare baseline.json vs candidate.json profiler cards")
    pd.add_argument("baseline", help="Baseline loom.prof.v1 JSON")
    pd.add_argument("candidate", help="Candidate loom.prof.v1 JSON")
    pd.add_argument("--noise-pct", type=float, default=1.5)
    pd.add_argument("--json", help="Write diff JSON to path")
    pd.add_argument("--json-stdout", action="store_true")

    # sqtt-status
    pq = sub.add_parser("sqtt-status", help="Show KFD / libamdf SQTT capability assessment (offline)")
    pq.add_argument("--json-stdout", action="store_true")

    args = p.parse_args(argv_list)

    if args.cmd == "gpu":
        card = build_gpu_card(
            source_path=args.source,
            report_path=args.report,
            hal_trace_path=args.hal_trace,
            probe_dump_path=args.probe_dump,
            probe_map_path=args.probe_map,
            bytes_json_path=args.bytes_json,
            dram_floor_gbps=args.dram_floor_gbps,
            loom_bin=args.loom_bin,
        )
        _write_json(args.json, card)
        print(json.dumps(card, indent=2) if args.json_stdout else render_card_text(card))
        return 0

    if args.cmd == "npu":
        card = build_npu_card(
            source_path=args.source,
            report_path=args.report,
            psamp_path=args.psamp,
            pmap_path=args.pmap,
            exec_ms=args.exec_ms,
            flops=args.flops,
            bytes_transferred=args.bytes,
            sparse_2_4=args.sparse,
            rw_mode=args.rw_mode,
            h_clock_mhz=args.h_clock_mhz,
            live_clock=args.live_clock,
            loom_bin=args.loom_bin,
        )
        _write_json(args.json, card)
        print(json.dumps(card, indent=2) if args.json_stdout else render_card_text(card))
        return 0

    if args.cmd == "inject":
        with open(args.source, "r", encoding="utf-8") as f:
            src = f.read()
        probed, pmap = lp.inject_probes(
            src,
            source_file=args.source,
            clock_mode=args.clock,
            auto_loops=not args.no_auto_loops,
            kernel_filter=args.kernel,
        )
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(probed)
        if args.map_out:
            _write_json(args.map_out, pmap)

        if args.verify_isa:
            ver = lp.verify_probe_isa(
                args.source,
                clock_mode=args.clock,
                auto_loops=not args.no_auto_loops,
                kernel_filter=args.kernel,
                loom_bin=args.loom_bin,
            )
            _write_json(args.json, ver)
            print(json.dumps(ver, indent=2))
            return 0 if ver.get("ok") else 1
        _write_json(args.json, pmap)
        print(f"injected {pmap['num_regions']} region probe(s) (clock={args.clock})")
        return 0

    if args.cmd == "strip":
        with open(args.source, "r", encoding="utf-8") as f:
            src = f.read()
        stripped = lp.strip_probes(src)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(stripped)
        else:
            sys.stdout.write(stripped)
        return 0

    if args.cmd == "diff":
        with open(args.baseline, "r", encoding="utf-8") as f:
            base = json.load(f)
        with open(args.candidate, "r", encoding="utf-8") as f:
            cand = json.load(f)
        d = diff_profiles(base, cand, noise_pct=args.noise_pct)
        _write_json(args.json, d)
        print(json.dumps(d, indent=2) if args.json_stdout else render_diff_text(d, args.baseline, args.candidate))
        return 0

    if args.cmd == "sqtt-status":
        if args.json_stdout:
            print(json.dumps(SQTT_STATUS_REPORT, indent=2))
        else:
            print(f"=== SQTT STATUS [{SQTT_STATUS_REPORT['target']}] ===")
            print(f"sqtt_supported_without_pmc: {SQTT_STATUS_REPORT['sqtt_supported_without_pmc']}")
            print(f"reason: {SQTT_STATUS_REPORT['why_no_sqtt_prototype']}")
            print(f"alternative: {SQTT_STATUS_REPORT['native_safe_alternative']}")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
