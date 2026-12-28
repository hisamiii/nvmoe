#!/usr/bin/env python3
"""loom_npu_prof.py - XDNA2 (AIE2P) PC-sampling, pmap, clock & VLIW profiler.

Integrates:
  1. External `psamp` / `pmap.py` outputs (auto-detected if present under
     /home/q/Development/Scratch/npu or passed via --psamp / --pmap) AND
     built-in parsers for psamp text/CSV/JSON + pmap text/JSON + raw AIE2P
     Core_Status register bitmasks.
  2. Live `DRM_AMDXDNA_QUERY_CLOCK_METADATA` (`h_clock_mhz`, `mp_npu_mhz`,
     `power_mode`, `clk_max_mhz`) via Linux ioctl matching
     /usr/include/drm/amdxdna_accel.h & runtime/loom_npu_hal.cc -- strictly
     gated behind explicit opt-in (`query_xdna_clock_metadata`, NEVER called
     during offline analysis).
  3. Loom AIE2P compile-report + `.loom` / generator (`gen_*.py`) line mapper:
     correlates hot PCs, lock stalls, DMA waits, and VLIW bundle issue slots
     directly back to `.loom` and generator source lines!

Flowz13 Strix Halo XDNA2 ground-truth ceilings:
  - 32 compute tiles @ 1.80 GHz H-clock (DPM Turbo)
  - 58.98 TF dense BFP16 (60 TF nominal) / 117.96 TF 2:4 sparse (120 TF nominal)
  - 60.0 GB/s DRAM read-only / 80.0 GB/s combined read+write
  - 64 KiB tile-local memory = 4 x 16 KiB banks per compute tile
"""

from __future__ import annotations

import csv
import fcntl
import io
import json
import os
import re
import struct
from typing import Dict, List, Optional, Sequence, Tuple

SCRATCH_NPU_DIR_DEFAULT = "/home/q/Development/Scratch/npu"

XDNA2_TILES_DEFAULT = 32
XDNA2_DEFAULT_H_CLOCK_MHZ = 1800.0
XDNA2_DENSE_TFLOPS_PEAK = 58.98
XDNA2_SPARSE_TFLOPS_PEAK = 117.96
XDNA2_DRAM_READ_GBPS = 60.0
XDNA2_DRAM_RW_GBPS = 80.0
AIE2P_BANK_BYTES = 16384

# Linux DRM_IOCTL_AMDXDNA_GET_INFO = _IOWR('d', 0x40 + 7, struct amdxdna_drm_get_info)
# struct amdxdna_drm_get_info { __u32 param; __u32 buffer_size; __u64 buffer; } (16 bytes)
_DRM_IOCTL_AMDXDNA_GET_INFO = 0xC0106447
_DRM_AMDXDNA_QUERY_CLOCK_METADATA = 3
_DRM_AMDXDNA_GET_POWER_MODE = 9
_DRM_AMDXDNA_QUERY_RESOURCE_INFO = 12

# AIE2P Core_Status register stall bit classification (AMD AIE-ML / AIE2P architecture)
AIE2P_CORE_STATUS_BITS = {
    0: "enable",
    1: "reset",
    2: "mem_stall_s",
    3: "mem_stall_w",
    4: "mem_stall_n",
    5: "mem_stall_e",
    6: "lock_stall_s",
    7: "lock_stall_w",
    8: "lock_stall_n",
    9: "lock_stall_e",
    10: "stream_stall_ss0",
    11: "stream_stall_ms0",
    12: "cascade_stall_scd",
    13: "cascade_stall_mcd",
    14: "debug_halt",
    15: "ecc_error_stall",
    16: "ecc_scrubbing_stall",
    17: "error_halt",
    20: "core_done",
}

_STALL_NORMALIZE = {
    "active": "active_compute",
    "compute": "active_compute",
    "running": "active_compute",
    "run": "active_compute",
    "exec": "active_compute",
    "vliw": "active_compute",
    "mma": "active_compute",
    "lock": "lock_stall",
    "lock_stall": "lock_stall",
    "lock_stall_s": "lock_stall",
    "lock_stall_w": "lock_stall",
    "lock_stall_n": "lock_stall",
    "lock_stall_e": "lock_stall",
    "dma": "dma_wait",
    "dma_wait": "dma_wait",
    "dma_stall": "dma_wait",
    "bd_wait": "dma_wait",
    "stream": "stream_stall",
    "stream_stall": "stream_stall",
    "stream_stall_ss0": "stream_stall",
    "stream_stall_ms0": "stream_stall",
    "mem": "mem_stall",
    "mem_stall": "mem_stall",
    "mem_stall_s": "mem_stall",
    "mem_stall_w": "mem_stall",
    "mem_stall_n": "mem_stall",
    "mem_stall_e": "mem_stall",
    "bank_conflict": "mem_stall",
    "cascade": "cascade_stall",
    "cascade_stall": "cascade_stall",
    "cascade_stall_scd": "cascade_stall",
    "cascade_stall_mcd": "cascade_stall",
    "idle": "idle_done",
    "done": "idle_done",
    "core_done": "idle_done",
    "halt": "idle_done",
    "reset": "idle_done",
}


def detect_external_npu_tools(base_dir: str = SCRATCH_NPU_DIR_DEFAULT) -> Dict:
    """Check whether external psamp / pmap.py exist on disk (read-only)."""
    psamp_path = os.path.join(base_dir, "psamp")
    pmap_path = os.path.join(base_dir, "pmap.py")
    return {
        "base_dir": base_dir,
        "base_dir_exists": os.path.isdir(base_dir),
        "psamp_path": psamp_path if os.path.isfile(psamp_path) else None,
        "pmap_path": pmap_path if os.path.isfile(pmap_path) else None,
    }


def query_xdna_clock_metadata(accel_path: str = "/dev/accel/accel0") -> Dict:
    """Query live XDNA2 clock metadata via DRM_AMDXDNA_QUERY_CLOCK_METADATA.

    WARNING: Opens /dev/accel/accel0. Call ONLY when live NPU query is
    explicitly requested by the user (`--live-clock`), NEVER in offline mode.
    """
    import ctypes

    fd = os.open(accel_path, os.O_RDWR | os.O_CLOEXEC)
    try:
        out = {
            "accel_path": accel_path,
            "power_mode": None,
            "mp_npu_mhz": None,
            "h_clock_mhz": None,
            "clk_max_mhz": None,
            "tops_max": None,
            "tops_curr": None,
            "task_curr": None,
        }

        def _get_info(param: int, buf_size: int) -> Optional[bytes]:
            buf = ctypes.create_string_buffer(buf_size)
            req = bytearray(struct.pack("<IIQ", param, buf_size, ctypes.addressof(buf)))
            try:
                fcntl.ioctl(fd, _DRM_IOCTL_AMDXDNA_GET_INFO, req, True)
                return buf.raw
            except OSError:
                return None

        pm = _get_info(_DRM_AMDXDNA_GET_POWER_MODE, 8)
        if pm:
            out["power_mode"] = pm[0]

        # struct amdxdna_drm_query_clock_metadata = 2 * { char name[16]; u32 freq_mhz; u32 pad; } = 48 B
        cm = _get_info(_DRM_AMDXDNA_QUERY_CLOCK_METADATA, 48)
        if cm:
            mp_mhz = struct.unpack_from("<I", cm, 16)[0]
            h_mhz = struct.unpack_from("<I", cm, 40)[0]
            out["mp_npu_mhz"] = mp_mhz
            out["h_clock_mhz"] = h_mhz

        # struct amdxdna_drm_get_resource_info = 5 * u64 = 40 B
        ri = _get_info(_DRM_AMDXDNA_QUERY_RESOURCE_INFO, 40)
        if ri:
            clk_max, tops_max, _task_max, tops_curr, task_curr = struct.unpack_from("<5Q", ri, 0)
            out["clk_max_mhz"] = clk_max
            out["tops_max"] = tops_max
            out["tops_curr"] = tops_curr
            out["task_curr"] = task_curr

        return out
    finally:
        os.close(fd)


def classify_core_status(status_val: int) -> str:
    """Decode AIE2P Core_Status register bitmask into canonical stall class."""
    if status_val & (1 << 20):  # core_done
        return "idle_done"
    if status_val & (0xF << 6):  # lock_stall S/W/N/E
        return "lock_stall"
    if status_val & (0x3 << 10):  # stream_stall SS0/MS0
        return "stream_stall"
    if status_val & (0xF << 2):  # mem_stall S/W/N/E
        return "mem_stall"
    if status_val & (0x3 << 12):  # cascade_stall
        return "cascade_stall"
    if status_val & ((1 << 14) | (1 << 17) | (1 << 1)):  # halt/reset
        return "idle_done"
    if status_val & (1 << 0):  # enable
        return "active_compute"
    return "idle_done"


def normalize_stall_state(raw: object) -> str:
    if isinstance(raw, int):
        return classify_core_status(raw)
    s = str(raw or "").strip().lower()
    if s.startswith("0x"):
        try:
            return classify_core_status(int(s, 16))
        except ValueError:
            pass
    if s.isdigit():
        return classify_core_status(int(s))
    if s in _STALL_NORMALIZE:
        return _STALL_NORMALIZE[s]
    for k, v in _STALL_NORMALIZE.items():
        if k in s:
            return v
    return "active_compute" if not s else s


def parse_psamp(text: str) -> Dict:
    """Parse XDNA2 psamp output in JSON, CSV, or key=value / columnar text form.

    Returns normalized dict:
      {
        "h_clock_mhz": Optional[float],
        "total_samples": int,
        "samples": [{"pc": int, "pc_hex": str, "count": int, "state": str,
                     "tile": Optional[str], "symbol": Optional[str]}],
        "stall_counts": {state: count},
        "stall_pct": {state: pct},
      }
    """
    stripped = text.strip()
    h_clock_mhz: Optional[float] = None
    rows: List[Dict] = []

    if not stripped:
        return {
            "h_clock_mhz": None,
            "total_samples": 0,
            "samples": [],
            "stall_counts": {},
            "stall_pct": {},
        }

    # 1. JSON format
    if stripped.startswith("{") or stripped.startswith("["):
        doc = json.loads(stripped)
        if isinstance(doc, dict):
            if doc.get("h_clock_mhz") is not None:
                h_clock_mhz = float(doc["h_clock_mhz"])
            elif doc.get("clock_mhz") is not None:
                h_clock_mhz = float(doc["clock_mhz"])
            raw_list = doc.get("samples") or doc.get("pcs") or doc.get("records")
            if isinstance(raw_list, list):
                for item in raw_list:
                    pc_raw = item.get("pc", 0)
                    pc = int(pc_raw, 0) if isinstance(pc_raw, str) else int(pc_raw)
                    cnt = int(item.get("count", item.get("samples", 1)))
                    st = normalize_stall_state(
                        item.get("state", item.get("stall", item.get("core_status", "active")))
                    )
                    tile = item.get("tile")
                    if tile is None and "col" in item and "row" in item:
                        tile = f"({item['col']},{item['row']})"
                    rows.append({
                        "pc": pc,
                        "pc_hex": f"0x{pc:04x}",
                        "count": cnt,
                        "state": st,
                        "tile": tile,
                        "symbol": item.get("symbol"),
                    })
            elif isinstance(doc.get("pc_histogram"), dict):
                for k, v in doc["pc_histogram"].items():
                    pc = int(k, 0)
                    cnt = int(v) if isinstance(v, (int, float)) else int(v.get("count", 0))
                    st = normalize_stall_state(
                        v.get("state", "active") if isinstance(v, dict) else "active"
                    )
                    rows.append({
                        "pc": pc,
                        "pc_hex": f"0x{pc:04x}",
                        "count": cnt,
                        "state": st,
                        "tile": None,
                        "symbol": v.get("symbol") if isinstance(v, dict) else None,
                    })
        elif isinstance(doc, list):
            for item in doc:
                pc_raw = item.get("pc", 0)
                pc = int(pc_raw, 0) if isinstance(pc_raw, str) else int(pc_raw)
                cnt = int(item.get("count", item.get("samples", 1)))
                st = normalize_stall_state(item.get("state", item.get("core_status", "active")))
                rows.append({
                    "pc": pc,
                    "pc_hex": f"0x{pc:04x}",
                    "count": cnt,
                    "state": st,
                    "tile": item.get("tile"),
                    "symbol": item.get("symbol"),
                })
    else:
        lines = stripped.splitlines()
        # Check for header metadata like `h_clock_mhz=1800` or `H-clock: 1800 MHz`
        for line in lines[:10]:
            cm = re.search(r"(?:h_clock_mhz|h_clk|h-clock)\s*[:=]\s*([\d.]+)", line, re.I)
            if cm:
                h_clock_mhz = float(cm.group(1))

        # 2. CSV format detection
        first_non_comment = next(
            (ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#")), ""
        )
        if "," in first_non_comment and "pc" in first_non_comment.lower():
            data_lines = [ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]
            reader = csv.DictReader(io.StringIO("\n".join(data_lines)))
            for rec in reader:
                low = {k.strip().lower(): (v.strip() if v else "") for k, v in rec.items() if k}
                if "pc" not in low or not low["pc"]:
                    continue
                pc = int(low["pc"], 0)
                cnt = int(low.get("count") or low.get("samples") or 1)
                st = normalize_stall_state(
                    low.get("state") or low.get("stall") or low.get("core_status") or "active"
                )
                tile = low.get("tile")
                if not tile and "col" in low and "row" in low:
                    tile = f"({low['col']},{low['row']})"
                rows.append({
                    "pc": pc,
                    "pc_hex": f"0x{pc:04x}",
                    "count": cnt,
                    "state": st,
                    "tile": tile or None,
                    "symbol": low.get("symbol") or None,
                })
        else:
            # 3. Free-form key=value or columnar text format:
            #    col=0 row=2 pc=0x01a4 count=412 state=LOCK_STALL
            #    0x01a4  412  34.2%  LOCK_STALL  tile(0,2)
            kv_pc_re = re.compile(r"\bpc\s*=\s*(0x[0-9a-fA-F]+|\d+)")
            kv_cnt_re = re.compile(r"\b(?:count|samples|n)\s*=\s*(\d+)")
            kv_st_re = re.compile(r"\b(?:state|stall|status|core_status)\s*=\s*([A-Za-z0-9_]+)")
            kv_col_re = re.compile(r"\bcol\s*=\s*(\d+)")
            kv_row_re = re.compile(r"\brow\s*=\s*(\d+)")
            col_re = re.compile(
                r"^\s*(0x[0-9a-fA-F]+)\s+(\d+)(?:\s+[\d.]+%)?\s+([A-Za-z0-9_]+)(?:\s+(\S+))?"
            )
            for line in lines:
                s = line.strip()
                if not s or s.startswith("#") or s.startswith("==="):
                    continue
                m_pc = kv_pc_re.search(s)
                if m_pc:
                    pc = int(m_pc.group(1), 0)
                    m_cnt = kv_cnt_re.search(s)
                    cnt = int(m_cnt.group(1)) if m_cnt else 1
                    m_st = kv_st_re.search(s)
                    st = normalize_stall_state(m_st.group(1) if m_st else "active")
                    m_c, m_r = kv_col_re.search(s), kv_row_re.search(s)
                    tile = f"({m_c.group(1)},{m_r.group(1)})" if (m_c and m_r) else None
                    rows.append({
                        "pc": pc,
                        "pc_hex": f"0x{pc:04x}",
                        "count": cnt,
                        "state": st,
                        "tile": tile,
                        "symbol": None,
                    })
                    continue
                m_col = col_re.match(s)
                if m_col:
                    pc = int(m_col.group(1), 0)
                    cnt = int(m_col.group(2))
                    st = normalize_stall_state(m_col.group(3))
                    tile = m_col.group(4)
                    rows.append({
                        "pc": pc,
                        "pc_hex": f"0x{pc:04x}",
                        "count": cnt,
                        "state": st,
                        "tile": tile,
                        "symbol": None,
                    })

    # Aggregate by (pc, state)
    agg: Dict[Tuple[int, str], Dict] = {}
    stall_counts: Dict[str, int] = {}
    total_samples = 0
    for r in rows:
        key = (r["pc"], r["state"])
        a = agg.setdefault(key, {
            "pc": r["pc"],
            "pc_hex": r["pc_hex"],
            "count": 0,
            "state": r["state"],
            "tiles": set(),
            "symbol": r.get("symbol"),
        })
        a["count"] += r["count"]
        if r.get("tile"):
            a["tiles"].add(r["tile"])
        if r.get("symbol") and not a["symbol"]:
            a["symbol"] = r["symbol"]
        stall_counts[r["state"]] = stall_counts.get(r["state"], 0) + r["count"]
        total_samples += r["count"]

    merged = []
    for a in agg.values():
        merged.append({
            "pc": a["pc"],
            "pc_hex": a["pc_hex"],
            "count": a["count"],
            "pct": round(100.0 * a["count"] / total_samples, 2) if total_samples else 0.0,
            "state": a["state"],
            "tiles": sorted(a["tiles"]),
            "symbol": a["symbol"],
        })
    merged.sort(key=lambda x: x["count"], reverse=True)
    stall_pct = {
        k: round(100.0 * v / total_samples, 2) if total_samples else 0.0
        for k, v in sorted(stall_counts.items(), key=lambda kv: kv[1], reverse=True)
    }
    return {
        "h_clock_mhz": h_clock_mhz,
        "total_samples": total_samples,
        "samples": merged,
        "stall_counts": stall_counts,
        "stall_pct": stall_pct,
    }


def parse_pmap(text: str) -> List[Dict]:
    """Parse pmap.py PC-to-source/VLIW bundle map (JSON or text).

    Returns sorted list of entries:
      {"pc": int, "end_pc": int, "symbol": str, "file": str, "line": Optional[int],
       "end_line": Optional[int], "gen_file": Optional[str], "gen_line": Optional[int],
       "vliw_bundle": str}
    """
    stripped = text.strip()
    if not stripped:
        return []

    entries: List[Dict] = []
    if stripped.startswith("{") or stripped.startswith("["):
        doc = json.loads(stripped)
        if isinstance(doc, dict):
            raw_list = doc.get("entries") or doc.get("pcs")
            if isinstance(raw_list, list):
                items = raw_list
            else:
                items = [{"pc": k, **(v if isinstance(v, dict) else {"symbol": str(v)})}
                         for k, v in doc.items()]
        else:
            items = doc
        for it in items:
            pc_raw = it.get("pc", 0)
            pc = int(pc_raw, 0) if isinstance(pc_raw, str) else int(pc_raw)
            end_raw = it.get("end_pc", pc)
            end_pc = int(end_raw, 0) if isinstance(end_raw, str) else int(end_raw)
            vliw = it.get("vliw_bundle") or it.get("bundle") or it.get("op") or ""
            if isinstance(vliw, list):
                vliw = " | ".join(str(x) for x in vliw)
            entries.append({
                "pc": pc,
                "end_pc": max(pc, end_pc),
                "symbol": it.get("symbol", ""),
                "file": it.get("file", ""),
                "line": it.get("line"),
                "end_line": it.get("end_line", it.get("line")),
                "gen_file": it.get("gen_file"),
                "gen_line": it.get("gen_line"),
                "vliw_bundle": str(vliw),
            })
    else:
        # Text line formats:
        #   0x01a4: mma_2x2_core+0x44  kernels/npu/foo.loom:52  gen:gen_foo.py:142  [mma | vlda]
        #   0x01a4-0x01bc  mma_2x2_core  kernels/npu/foo.loom:52-60  [vlda.pop | mma]
        line_re = re.compile(
            r"^\s*(0x[0-9a-fA-F]+)(?:\s*-\s*(0x[0-9a-fA-F]+))?:?\s+(\S+)\s+"
            r"([^:\s\[]+):(\d+)(?:-(\d+))?(.*)$"
        )
        gen_re = re.compile(r"(?:gen:|from:)?([A-Za-z0-9_./-]+\.py):(\d+)")
        vliw_re = re.compile(r"\[([^\]]+)\]")
        for ln in stripped.splitlines():
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            m = line_re.match(s)
            if not m:
                continue
            pc = int(m.group(1), 0)
            end_pc = int(m.group(2), 0) if m.group(2) else pc
            sym = m.group(3)
            src_file = m.group(4)
            line_no = int(m.group(5))
            end_line = int(m.group(6)) if m.group(6) else line_no
            rest = m.group(7) or ""
            gm = gen_re.search(rest)
            vm = vliw_re.search(rest)
            entries.append({
                "pc": pc,
                "end_pc": max(pc, end_pc),
                "symbol": sym,
                "file": src_file,
                "line": line_no,
                "end_line": end_line,
                "gen_file": gm.group(1) if gm else None,
                "gen_line": int(gm.group(2)) if gm else None,
                "vliw_bundle": vm.group(1).strip() if vm else "",
            })

    entries.sort(key=lambda e: (e["pc"], e["end_pc"]))
    return entries


def lookup_pmap(pmap_entries: Sequence[Dict], pc: int) -> Optional[Dict]:
    """Find best matching pmap entry for PC (exact or containing range)."""
    best = None
    for e in pmap_entries:
        if e["pc"] <= pc <= e["end_pc"]:
            return e
        if e["pc"] <= pc:
            best = e
        else:
            break
    # Only snap to nearest preceding entry within 64 bytes (AIE2P VLIW bundle max = 16 B)
    if best is not None and (pc - best["end_pc"]) <= 64:
        return best
    return None


def analyze_npu_loom_source(loom_path: str) -> Dict:
    """Parse AIE2P .loom source to extract functions, VLIW op mix, lock/DMA ops, and line map."""
    with open(loom_path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    fn_re = re.compile(r"^\s*(?:low\.func\.def|func\.def|kernel\.def)\b.*?@([A-Za-z0-9_.\-]+)\s*\(")
    gen_re = re.compile(r"//.*?(?:gen|generator|source):\s*([A-Za-z0-9_./-]+\.py):(\d+)")

    cur_fn = "<module>"
    cur_gen: Tuple[Optional[str], Optional[int]] = (None, None)
    functions: Dict[str, Dict] = {}
    op_lines: List[Dict] = []

    for lineno, raw in enumerate(lines, 1):
        gm = gen_re.search(raw)
        if gm:
            cur_gen = (gm.group(1), int(gm.group(2)))
        fm = fn_re.match(raw)
        if fm:
            cur_fn = fm.group(1)
            functions.setdefault(cur_fn, {
                "function": cur_fn,
                "start_line": lineno,
                "mma_ops": 0,
                "vload_ops": 0,
                "vstore_ops": 0,
                "lock_ops": 0,
                "dma_ops": 0,
                "scalar_ops": 0,
            })
        s = raw.strip()
        if not s or s.startswith("//"):
            continue
        fn_stat = functions.get(cur_fn)
        if fn_stat is None:
            continue
        op_kind = None
        if "mma." in s or "mac." in s:
            fn_stat["mma_ops"] += 1
            op_kind = "mma"
        elif any(tok in s for tok in ("vlda.", "vldb.", "vld.")):
            fn_stat["vload_ops"] += 1
            op_kind = "vload"
        elif any(tok in s for tok in ("vst.", "vsta.")):
            fn_stat["vstore_ops"] += 1
            op_kind = "vstore"
        elif any(tok in s for tok in ("acq", "rel", "lock")):
            fn_stat["lock_ops"] += 1
            op_kind = "lock"
        elif any(tok in s for tok in ("dma", "bd.", "shim", "tile.dma")):
            fn_stat["dma_ops"] += 1
            op_kind = "dma"
        elif any(tok in s for tok in ("mova.", "padda.", "add.", "mov.")):
            fn_stat["scalar_ops"] += 1
            op_kind = "scalar"

        if op_kind:
            op_lines.append({
                "line": lineno,
                "function": cur_fn,
                "op_kind": op_kind,
                "gen_file": cur_gen[0],
                "gen_line": cur_gen[1],
                "text": s[:96],
            })

    return {
        "file": loom_path,
        "line_count": len(lines),
        "functions": list(functions.values()),
        "op_count": len(op_lines),
    }


def correlate_psamp_pmap(
    psamp_data: Dict,
    pmap_entries: Sequence[Dict],
    source_file: str = "",
    total_exec_ms: Optional[float] = None,
    h_clock_mhz: Optional[float] = None,
) -> List[Dict]:
    """Join PC sample histogram with pmap entries -> unified line-attributed hotspots."""
    clk_mhz = h_clock_mhz or psamp_data.get("h_clock_mhz") or XDNA2_DEFAULT_H_CLOCK_MHZ
    total_samples = psamp_data.get("total_samples") or 0
    hotspots: List[Dict] = []

    for row in psamp_data.get("samples") or []:
        pc = row["pc"]
        pm = lookup_pmap(pmap_entries, pc) if pmap_entries else None
        pct = row["pct"]
        est_us = (total_exec_ms * 1000.0 * (pct / 100.0)) if total_exec_ms is not None else None
        est_cycles = (est_us * clk_mhz) if est_us is not None else None
        hotspots.append({
            "id": f"pc:{row['pc_hex']}:{row['state']}",
            "kernel": (pm["symbol"] if pm and pm.get("symbol") else row.get("symbol") or "aie2p_core"),
            "name": (pm["vliw_bundle"] if pm and pm.get("vliw_bundle") else row["pc_hex"]),
            "pc_hex": row["pc_hex"],
            "file": (pm["file"] if pm and pm.get("file") else source_file),
            "start_line": pm.get("line") if pm else None,
            "end_line": pm.get("end_line") if pm else None,
            "gen_file": pm.get("gen_file") if pm else None,
            "gen_line": pm.get("gen_line") if pm else None,
            "pct_cycles": pct,
            "sample_count": row["count"],
            "total_ticks": int(est_cycles) if est_cycles is not None else row["count"],
            "avg_us": round(est_us, 3) if est_us is not None else None,
            "stall_class": row["state"],
            "tiles": row.get("tiles") or [],
            "detail": (
                f"pc={row['pc_hex']} [{pm['vliw_bundle']}]"
                if pm and pm.get("vliw_bundle")
                else f"pc={row['pc_hex']}"
            ),
        })

    hotspots.sort(key=lambda h: h["pct_cycles"], reverse=True)
    return hotspots


def compute_xdna2_roofline(
    exec_ms: float,
    flops: Optional[float] = None,
    bytes_transferred: Optional[float] = None,
    sparse_2_4: bool = False,
    rw_mode: str = "rw",
    h_clock_mhz: float = XDNA2_DEFAULT_H_CLOCK_MHZ,
) -> Dict:
    """Compute XDNA2 roofline vs flowz13 ceilings scaled by live h_clock_mhz."""
    clk_scale = h_clock_mhz / XDNA2_DEFAULT_H_CLOCK_MHZ if h_clock_mhz > 0 else 1.0
    base_tf = XDNA2_SPARSE_TFLOPS_PEAK if sparse_2_4 else XDNA2_DENSE_TFLOPS_PEAK
    peak_tf = round(base_tf * clk_scale, 2)
    dram_floor = XDNA2_DRAM_READ_GBPS if rw_mode == "read" else XDNA2_DRAM_RW_GBPS

    achieved_tf = (flops / (exec_ms * 1e-3) / 1e12) if (flops and exec_ms > 0) else None
    achieved_gbps = (
        (bytes_transferred / (exec_ms * 1e-3) / 1e9)
        if (bytes_transferred and exec_ms > 0)
        else None
    )
    return {
        "h_clock_mhz": round(h_clock_mhz, 1),
        "sparse_2_4": sparse_2_4,
        "peak_tflops": peak_tf,
        "dram_floor_gbps": dram_floor,
        "achieved_tflops": round(achieved_tf, 2) if achieved_tf is not None else None,
        "pct_compute_peak": round(100.0 * achieved_tf / peak_tf, 1) if achieved_tf is not None else None,
        "achieved_gbps": round(achieved_gbps, 2) if achieved_gbps is not None else None,
        "pct_dram_floor": round(100.0 * achieved_gbps / dram_floor, 1) if achieved_gbps is not None else None,
    }
