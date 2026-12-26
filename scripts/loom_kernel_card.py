#!/usr/bin/env python3
"""loom_kernel_card.py - one-screen bottleneck card for loom .loom kernels.

Stdlib-only. CPU-only by construction: every subprocess runs with
HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES="" and this
tool never opens /dev/kfd, /dev/dri/render*, or /dev/accel/*.

Inputs (auto-detected by extension):
  *.loom   compile on CPU with loom-compile --compile-report=details, then
           llvm-readelf --notes + llvm-objdump -d --mcpu=gfx1151 on the hsaco
  *.json   an existing loom compile report (details or summary mode)
  *.hsaco  readelf notes + objdump disassembly of an existing artifact
  *.txt    precomputed objdump -d text (with --notes-text for readelf text)

Sections:
  1. RDNA3.5 gfx1151 occupancy + exact cliff margins (cross-checked against the
     compiler's own residency.unique_limiting_resource cliff data when present)
  2. static memory/compute economics (source/issued/dynamic-issued bytes, mix)
  3. emitted ISA disassembly anatomy (per kernel entry)
  4. roofline + pareto join vs a measured DRAM ceiling (--profile-log)
  5. AIE2P NPU support (spills/hazards, VLIW mix, 4x16 KiB bank warnings)
  6. --diff base cand concise candidate-vs-baseline delta
  7. gap attribution + anti-impossible-bs verdict: grid starvation/tail-wave
     flags, byte-amplification leak flag, ISA waste metrics, peak-live VGPR
     hotspot localization, and the mandatory CEILING_PROVEN / PROVEN_HEADROOM /
     UNPROVEN_INSUFFICIENT_DATA gate verdict with top-3 attack vectors and a
     falsification ablation recipe (--agent-block prints the compact prompt
     block). ceiling numbers are flowz13 ground truth, flag-overridable.

All parsers are grounded in real loom 0.3 output schemas captured from
loom-compile --compile-report=details on the v6 kernels; no guessed fields.
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile

LOOM_BIN_DEFAULT = "/home/q/Development/Scratch/loom-0.3/venv/bin"
READELF_DEFAULT = "/usr/lib/llvm/23/bin/llvm-readelf"
OBJDUMP_DEFAULT = "/usr/lib/llvm/23/bin/llvm-objdump"
GPU_TARGET_DEFAULT = "amdgpu:gfx1151"
NPU_TARGET_DEFAULT = "amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11"
CEILING_GBPS_DEFAULT = 250.0   # flowz13 proven live peak LPDDR5X
TARGET_GBPS_DEFAULT = 240.0    # recoverable-ms/tok reference rate
BIG_SPAN_SKIP_MB = 16.0        # auto-skip top-level report spans larger than this
LDS_DOMAIN_SIMDS = 4           # gfx1151 occupancy domain = 4 SIMDs (validated
                               # against 11 report cliff data points, see
                               # resource_tier(); cross-checked per entry)

# --- silicon ceilings: flowz13 ground truth (all overridable via flags) -----
# gfx1151: 40 CUs = 160 SIMDs; LPDDR5X-8000 datasheet nominal 256.0 GB/s;
# 250.0 GB/s proven live peak on flowz13. XDNA2: 32 tiles @ 1.80 GHz,
# 58.98 TF dense (60 TF nominal) / 117.96 TF 2:4 sparse (120 TF nominal);
# NPU DRAM 60.0 GB/s read-only, 80.0 GB/s combined read+write (default rw).
GFX1151_CUS_DEFAULT = 40                 # 40 CUs (flowz13 gfx1151)
GFX1151_SIMDS_PER_CU_DEFAULT = 4        # 40 CUs = 160 SIMDs
GFX1151_DRAM_FLOOR_GBPS_DEFAULT = 250.0  # proven live peak on flowz13
GFX1151_DRAM_NOMINAL_GBPS_DEFAULT = 256.0  # LPDDR5X-8000 datasheet nominal
XDNA2_TILES_DEFAULT = 32                 # 32 tiles (flowz13 strix halo)
XDNA2_CLOCK_GHZ_DEFAULT = 1.80
XDNA2_DENSE_TFLOPS_DEFAULT = 58.98       # 60 TF nominal
XDNA2_DENSE_NOMINAL_TFLOPS_DEFAULT = 60.0
XDNA2_SPARSE_TFLOPS_DEFAULT = 117.96     # 2:4 sparse, 120 TF nominal
XDNA2_SPARSE_NOMINAL_TFLOPS_DEFAULT = 120.0
XDNA2_DRAM_READ_GBPS_DEFAULT = 60.0      # read-only
XDNA2_DRAM_RW_GBPS_DEFAULT = 80.0        # combined read+write
XDNA2_DRAM_FLOOR_GBPS_DEFAULT = XDNA2_DRAM_RW_GBPS_DEFAULT  # default rw mode
# anti-bs gate thresholds (see evaluate_ceiling)
CEILING_DRAM_PCT_DEFAULT = 94.0      # gate (a) gpu: >= 94% of 250.0 = 235.0 GB/s
CEILING_NPU_DRAM_PCT_DEFAULT = 90.0  # gate (a) npu: >= 90% of 80.0 = 72.0 GB/s
CEILING_COMPUTE_PCT_DEFAULT = 85.0   # gate (a): >= 85% of compute peak
CEILING_BYTE_AMP_MAX_DEFAULT = 1.10  # gate (b): byte amplification <= 1.10
CEILING_GRID_UTIL_MIN_DEFAULT = 0.90  # gate (c): grid utilization >= 0.90
BYTE_AMP_FLAG_DEFAULT = 1.15         # leak flag threshold (advisory)
NARROW_LOAD_FLAG_DEFAULT = 0.50      # UNVECTORIZED LOADS threshold
WAITS_PER_VMEM_FLAG_DEFAULT = 1.5    # wait-state heaviness flag
DELAY_ALU_PER_100_VALU_FLAG_DEFAULT = 30.0


def scrub_env(extra=None):
    """Environment with all GPU/NPU visibility removed."""
    env = dict(os.environ)
    env["HIP_VISIBLE_DEVICES"] = ""
    env["ROCR_VISIBLE_DEVICES"] = ""
    env["CUDA_VISIBLE_DEVICES"] = ""
    if extra:
        env.update(extra)
    return env


def run_cmd(argv, timeout=280, env_extra=None, cwd=None):
    """Run a command with scrubbed env; return (rc, stdout, stderr)."""
    try:
        p = subprocess.run(
            argv, capture_output=True, text=True, timeout=timeout,
            env=scrub_env(env_extra), cwd=cwd,
        )
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        return 124, e.stdout or "", (e.stderr or "") + "\ntimeout expired"
    except FileNotFoundError as e:
        return 127, "", str(e)


# ---------------------------------------------------------------------------
# streaming top-level JSON span loader (keeps peak RSS low on 100+ MB reports)
# ---------------------------------------------------------------------------

def _skip_ws(text, i):
    n = len(text)
    while i < n and text[i] in " \t\r\n":
        i += 1
    return i


def _parse_string(text, i):
    """Parse a JSON string starting at text[i]=='"'. Return (value, next_i)."""
    assert text[i] == '"'
    i += 1
    out = []
    n = len(text)
    while i < n:
        c = text[i]
        if c == '"':
            return "".join(out), i + 1
        if c == "\\":
            nxt = text[i + 1]
            mapping = {'"': '"', "\\": "\\", "/": "/", "b": "\b",
                       "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
            if nxt == "u":
                out.append(chr(int(text[i + 2:i + 6], 16)))
                i += 6
                continue
            out.append(mapping.get(nxt, nxt))
            i += 2
            continue
        out.append(c)
        i += 1
    raise ValueError("unterminated string")


def _skip_value(text, i):
    """Return index just past the JSON value starting at i."""
    n = len(text)
    c = text[i]
    if c == '"':
        _, i = _parse_string(text, i)
        return i
    if c in "{[":
        depth = 0
        instr = False
        esc = False
        while i < n:
            ch = text[i]
            if instr:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    instr = False
            else:
                if ch == '"':
                    instr = True
                elif ch in "{[":
                    depth += 1
                elif ch in "}]":
                    depth -= 1
                    if depth == 0:
                        return i + 1
            i += 1
        raise ValueError("unterminated container")
    while i < n and text[i] not in ",}] \t\r\n":
        i += 1
    return i


def iter_top_spans(text):
    """Yield (key, value_start, value_end) for each member of the root object."""
    i = _skip_ws(text, 0)
    if i >= len(text) or text[i] != "{":
        raise ValueError("report root is not a JSON object")
    i += 1
    n = len(text)
    while True:
        i = _skip_ws(text, i)
        if i >= n or text[i] == "}":
            return
        key, i = _parse_string(text, i)
        i = _skip_ws(text, i)
        if text[i] != ":":
            raise ValueError("expected ':' after key %r" % key)
        i = _skip_ws(text, i + 1)
        vstart = i
        i = _skip_value(text, i)
        yield key, vstart, i
        i = _skip_ws(text, i)
        if i < n and text[i] == ",":
            i += 1


def load_report(path, include_keys=None, big_skip_mb=BIG_SPAN_SKIP_MB):
    """Load a loom compile report, skipping huge detail spans.

    Returns (report_dict, skipped) where skipped lists (key, megabytes) for
    spans too large to parse unless their key is in include_keys.
    """
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    report = {}
    skipped = []
    for key, a, b in iter_top_spans(text):
        size_mb = (b - a) / 1e6
        force = include_keys is not None and key in include_keys
        if include_keys is not None and not force:
            continue
        if size_mb > big_skip_mb and not force:
            skipped.append((key, round(size_mb, 2)))
            continue
        try:
            report[key] = json.loads(text[a:b])
        except json.JSONDecodeError:
            skipped.append((key, round(size_mb, 2)))
    del text
    return report, skipped


# ---------------------------------------------------------------------------
# llvm-readelf --notes parser (AMDGPU metadata YAML)
# ---------------------------------------------------------------------------

_NOTES_KERNELS_RE = re.compile(r"^amdhsa\.kernels:\s*$")
_NOTES_BLOCK_RE = re.compile(r"^  - \.[a-z]")   # new kernel block in the list
_NOTES_FIELD_RE = re.compile(r"^    \.([a-z_0-9]+):\s+(.+?)\s*$")


def parse_notes(text):
    """Parse llvm-readelf --notes output into {kernel: {field: value}}.

    Grounded in real output: the amdhsa.kernels YAML list starts each kernel
    block with '  - .args:'; block fields (.group_segment_fixed_size,
    .kernarg_segment_*, .name, .private_segment_fixed_size, .sgpr_count,
    .symbol, .vgpr_count, .wavefront_size) appear in sorted order, so several
    fields precede .name within the same block. Kernel args are 8-space
    indented and ignored here.
    """
    blocks = []
    cur = None
    in_kernels = False
    for line in text.splitlines():
        if _NOTES_KERNELS_RE.match(line):
            in_kernels = True
            continue
        if not in_kernels:
            continue
        if _NOTES_BLOCK_RE.match(line):
            cur = {}
            blocks.append(cur)
            continue
        if cur is None:
            continue
        if line.startswith("        "):  # kernel arg entries
            continue
        m = _NOTES_FIELD_RE.match(line)
        if m:
            key, val = m.group(1), m.group(2)
            try:
                val = int(val, 0)
            except ValueError:
                pass
            cur[key] = val
    kernels = {}
    for b in blocks:
        name = b.get("name") or b.get("symbol")
        if name:
            kernels[name] = b
    return kernels


# ---------------------------------------------------------------------------
# llvm-objdump -d parser (per kernel entry ISA anatomy)
# ---------------------------------------------------------------------------

_OBJDUMP_LABEL_RE = re.compile(r"^([0-9A-Fa-f]+) <(.+)>:\s*$")
_OBJDUMP_INSN_RE = re.compile(
    r"^\s+([a-z][a-z0-9_.]*)\s*(.*?)\s*//\s*([0-9A-Fa-f]+):\s*"
    r"((?:[0-9A-Fa-f]{8}\s*)+?)(?:\s*<[^>]*>)?\s*$")

_WIDTH_BYTES = {"b32": 4, "b64": 8, "b128": 16, "b256": 32,
                "u8": 1, "s8": 1, "u16": 2, "s16": 2,
                "u32": 4, "s32": 4, "u64": 8, "s64": 8}


def _width_of(mnemonic):
    for suffix, nbytes in _WIDTH_BYTES.items():
        if mnemonic.endswith("_" + suffix):
            return nbytes
    return None


def _new_isa_entry():
    return {
        "instruction_count": 0, "code_bytes": 0,
        "v_cndmask": 0, "s_waitcnt": 0, "s_delay_alu": 0, "s_barrier": 0,
        "s_cbranch": 0, "vmem_load": 0, "vmem_store": 0,
        "vmem_load_bytes": 0, "vmem_store_bytes": 0,
        "lds_read": 0, "lds_write": 0, "lds_read_bytes": 0,
        "lds_write_bytes": 0, "lds_other": 0, "smem": 0,
        "valu": 0, "v_fma": 0, "v_wmma": 0, "v_mfma": 0, "v_swmmac": 0,
        "load_w_unknown": 0, "store_w_unknown": 0,
        "valu_per_vmem": None,
    }


def parse_objdump(text):
    """Parse llvm-objdump -d output into per-kernel ISA anatomy dicts."""
    kernels = {}
    cur = None
    for line in text.splitlines():
        m = _OBJDUMP_LABEL_RE.match(line)
        if m:
            cur = m.group(2)
            kernels.setdefault(cur, _new_isa_entry())
            continue
        m = _OBJDUMP_INSN_RE.match(line)
        if not m or cur is None:
            continue
        mnemonic, operands, _addr, hexwords = m.groups()
        e = kernels[cur]
        nbytes = 4 * len(hexwords.split())
        e["code_bytes"] += nbytes
        e["instruction_count"] += 1
        op = operands.strip()

        if mnemonic.startswith("v_cndmask"):
            e["v_cndmask"] += 1
        if mnemonic == "s_waitcnt" or mnemonic.startswith("s_waitcnt_"):
            e["s_waitcnt"] += 1
            wm = re.search(r"(vmcnt|lgkmcnt|expcnt)\((\d+)\)", op)
            if wm:
                key = "wait_" + wm.group(1)
                e[key] = e.get(key, 0) + 1
        if mnemonic.startswith("s_delay_alu"):
            e["s_delay_alu"] += 1
        if mnemonic == "s_barrier":
            e["s_barrier"] += 1
        if mnemonic.startswith("s_cbranch") or mnemonic == "s_branch":
            e["s_cbranch"] += 1

        if mnemonic.startswith(("global_load", "buffer_load", "flat_load")):
            w = _width_of(mnemonic)
            e["vmem_load"] += 1
            e["vmem_load_bytes"] += (w or 4)
            if w:
                key = "load_w%d" % (w * 8)
                e[key] = e.get(key, 0) + 1
            else:
                e["load_w_unknown"] += 1
        elif mnemonic.startswith(("global_store", "buffer_store", "flat_store")):
            w = _width_of(mnemonic)
            e["vmem_store"] += 1
            e["vmem_store_bytes"] += (w or 4)
            if w:
                key = "store_w%d" % (w * 8)
                e[key] = e.get(key, 0) + 1
            else:
                e["store_w_unknown"] += 1
        elif mnemonic.startswith(("ds_load", "ds_read")):
            w = _width_of(mnemonic)
            e["lds_read"] += 1
            e["lds_read_bytes"] += (w or 4)
        elif mnemonic.startswith(("ds_store", "ds_write")):
            w = _width_of(mnemonic)
            e["lds_write"] += 1
            e["lds_write_bytes"] += (w or 4)
        elif mnemonic.startswith("ds_"):
            e["lds_other"] += 1
        elif mnemonic.startswith(("s_load", "s_store")):
            e["smem"] += 1

        if mnemonic.startswith("v_"):
            e["valu"] += 1
            if mnemonic.startswith(("v_fma", "v_fmac", "v_dot")):
                e["v_fma"] += 1
            if "wmma" in mnemonic:
                e["v_wmma"] += 1
            if "mfma" in mnemonic:
                e["v_mfma"] += 1
            if "swmmac" in mnemonic:
                e["v_swmmac"] += 1
    for e in kernels.values():
        vmem = e["vmem_load"] + e["vmem_store"]
        e["valu_per_vmem"] = round(e["valu"] / vmem, 2) if vmem else None
    return kernels


# ---------------------------------------------------------------------------
# gfx1151 occupancy model + cliff margins
# ---------------------------------------------------------------------------

def rounded_units(units, gran):
    if not units or units <= 0 or not gran:
        return 0
    return int(math.ceil(units / gran)) * gran


def _base_tier(pool, rounded, wg_flat, sub, is_lds):
    """Uncapped tier from pool/rounded; None means 'infinite' (zero usage)."""
    if rounded <= 0:
        return None
    per = pool // rounded
    if is_lds:
        if not wg_flat or not sub:
            return per
        return (per * wg_flat) // (LDS_DOMAIN_SIMDS * sub)
    return per


def resource_tier(row, wg_flat, sub, max_sub):
    """Tier (waves/SIMD) for one residency_constraints row.

    Model validated against the compiler's own independent_tier values and
    unique_limiting_resource cliff data on the v6 gfx1151 reports:
      vgpr/sgpr: tier = min(floor(pool/rounded), max_sub)
      lds:       tier = min((floor(pool/rounded)*wg_flat)//(4*sub), max_sub)
      slots:     fixed limit row, independent_tier used directly
    Pool units and allocation granularity are parsed from the report (they are
    already subgroup-size normalized: 1536/24 for wave32, 768/12 for wave64).
    """
    kind = row.get("kind")
    if kind == "fixed_limit":
        return row.get("independent_tier", max_sub)
    pool = row.get("pool_units") or 0
    gran = row.get("allocation_granularity") or 1
    units = row.get("units") or 0
    rounded = row.get("rounded_units")
    if rounded is None:
        rounded = rounded_units(units, gran)
    is_lds = row.get("name") == "amdgpu.lds"
    base = _base_tier(pool, rounded, wg_flat, sub, is_lds)
    if base is None:
        return max_sub
    return min(base, max_sub)


def cliff_margins(row, wg_flat, sub, max_sub):
    """Exact cliff margins for one resource row.

    Returns dict with tier, capped, cut {units,new_tier} (min raw units to cut
    for +1 tier), cut_note, add {units,cliff_units,new_tier} (min raw units to
    add before the tier drops). Margins are in raw unrounded units, matching
    the compiler's reduction_units_to_next_better_tier / next_worse fields.
    """
    pool = row.get("pool_units") or 0
    gran = row.get("allocation_granularity") or 1
    units = row.get("units") or 0
    rounded = row.get("rounded_units")
    if rounded is None:
        rounded = rounded_units(units, gran)
    is_lds = row.get("name") == "amdgpu.lds"
    kind = row.get("kind")
    out = {"tier": None, "capped": False, "cut": None, "cut_note": None,
           "add": None}
    if kind == "fixed_limit" or pool <= 0:
        out["tier"] = row.get("independent_tier", max_sub)
        out["cut_note"] = "fixed_limit"
        return out

    base = _base_tier(pool, rounded, wg_flat, sub, is_lds)
    tier = max_sub if base is None else min(base, max_sub)
    out["tier"] = tier
    out["capped"] = base is not None and base > max_sub

    def base_of(u):
        r = rounded_units(u, gran)
        return _base_tier(pool, r, wg_flat, sub, is_lds)

    # --- cut margin: min raw units to remove for tier+1 ---
    if tier >= max_sub:
        out["cut_note"] = "capped_at_max_waves"
    elif units <= 0:
        out["cut_note"] = "no_usage"
    else:
        if is_lds and wg_flat and sub:
            # (floor(pool/r')*wg)//(4*sub) >= tier+1
            #   <=> floor(pool/r') >= ceil((tier+1)*4*sub/wg)
            g = -(-(tier + 1) * LDS_DOMAIN_SIMDS * sub // wg_flat)
        else:
            g = tier + 1
        if g <= 0:
            out["cut_note"] = "no_gain"
        else:
            r_max = (pool // g // gran) * gran  # largest gran-multiple <= pool/g
            if r_max <= 0:
                out["cut_note"] = "no_gain"
            else:
                cut = units - r_max  # max raw u' with rounded(u') <= r_max is r_max
                if cut >= 1:
                    new_base = base_of(r_max)
                    out["cut"] = {"units": cut,
                                  "new_tier": (min(new_base, max_sub)
                                               if new_base is not None
                                               else max_sub)}
                else:
                    out["cut_note"] = "no_gain"

    # --- add margin: min raw units to add before tier drops ---
    if rounded > 0 or units > 0:
        # drop when base' < tier (uncapped) or base' < max_sub (capped);
        # unified: base' <= x_max where x_max = tier-1 (vgpr/sgpr) or
        # ceil(tier*4*sub/wg)-1 (lds)
        if is_lds and wg_flat and sub:
            x_max = -(-tier * LDS_DOMAIN_SIMDS * sub // wg_flat) - 1
        else:
            x_max = tier - 1
        if x_max >= 0:
            # need floor(pool/r') <= x_max  <=>  r' > pool/(x_max+1)
            limit = pool / (x_max + 1)
            r_min = (int(limit) // gran + 1) * gran
            if r_min <= limit:
                r_min += gran
            # minimal raw u that rounds up to r_min is r_min - gran + 1
            add = (r_min - gran + 1) - units
            if add >= 1:
                new_base = base_of(r_min - gran + 1)
                out["add"] = {
                    "units": add,
                    "cliff_units": units + add,
                    "new_tier": (min(new_base, max_sub)
                                 if new_base is not None else max_sub),
                }
    return out


def entry_occupancy(entry, constraints):
    """Occupancy block for one entry: tiers per resource + cliff margins."""
    tr = entry.get("target_resources") or {}
    wg = (entry.get("workload") or {}).get("workgroup_size") or {}
    wg_flat = wg.get("flat") or wg.get("x") or 0
    sub = tr.get("subgroup_size") or 0
    max_sub = tr.get("max_subgroups_per_simd") or 16
    fname = entry.get("function")

    resources = []
    for row in constraints:
        if row.get("function") != fname:
            continue
        margins = cliff_margins(row, wg_flat, sub, max_sub)
        resources.append({
            "name": row.get("name"),
            "kind": row.get("kind"),
            "units": row.get("units"),
            "rounded_units": row.get("rounded_units"),
            "pool_units": row.get("pool_units"),
            "allocation_granularity": row.get("allocation_granularity"),
            "independent_tier_report": row.get("independent_tier"),
            "limiting_report": row.get("limiting"),
            "tier_calc": margins["tier"],
            "capped": margins["capped"],
            "cut": margins["cut"],
            "cut_note": margins["cut_note"],
            "add": margins["add"],
        })

    mismatches = []
    for r in resources:
        rep = r["independent_tier_report"]
        calc = r["tier_calc"]
        if rep is not None and calc is not None and rep != calc:
            mismatches.append({"resource": r["name"], "report": rep,
                               "calc": calc})

    residency = tr.get("residency") or {}
    ulr = residency.get("unique_limiting_resource") or {}
    cliff_xcheck = None
    if ulr:
        mine = next((r for r in resources if r["name"] == ulr.get("name")),
                    None)
        cliff_xcheck = {"resource": ulr.get("name"),
                        "report_reduction_to_better": ulr.get(
                            "reduction_units_to_next_better_tier"),
                        "report_next_better_tier": residency.get(
                            "next_better_tier"),
                        "report_next_worse": ulr.get("next_worse")}
        if mine:
            cliff_xcheck["calc_cut"] = mine["cut"]
            cliff_xcheck["calc_add"] = mine["add"]
            rep_red = ulr.get("reduction_units_to_next_better_tier")
            if rep_red is not None and mine["cut"] is not None:
                cliff_xcheck["cut_agrees"] = (mine["cut"]["units"] == rep_red)
            nw = ulr.get("next_worse") or {}
            rep_add = nw.get("additional_units")
            if rep_add is not None and mine["add"] is not None:
                cliff_xcheck["add_agrees"] = (mine["add"]["units"] == rep_add)

    return {
        "function": fname,
        "workgroup_size": wg,
        "subgroup_size": sub,
        "max_subgroups_per_simd": max_sub,
        "resident_subgroups_per_simd": tr.get("resident_subgroups_per_simd"),
        "occupancy_percent": tr.get("occupancy_percent"),
        "limiting_resource": tr.get("limiting_resource"),
        "residency": residency,
        "resources": resources,
        "tier_mismatches": mismatches,
        "cliff_xcheck": cliff_xcheck,
        "vgpr_final": (tr.get("vector") or {}).get("final", {}).get(
            "register_count"),
        "sgpr_final": (tr.get("scalar") or {}).get("final", {}).get(
            "register_count"),
        "vgpr_scheduled_pressure": (tr.get("vector") or {}).get(
            "scheduled_pressure", {}).get("peak_live_units"),
        "sgpr_scheduled_pressure": (tr.get("scalar") or {}).get(
            "scheduled_pressure", {}).get("peak_live_units"),
        "lds_bytes": entry.get("local_memory_bytes"),
        "private_bytes": entry.get("private_memory_bytes"),
    }


# ---------------------------------------------------------------------------
# static economics
# ---------------------------------------------------------------------------

def entry_economics(entry, report):
    mix = entry.get("static_instruction_mix") or {}
    econ = ((report.get("economics") or {}).get("memory") or {}).get(
        "source_low") or {}
    sl_mem = (report.get("source_low") or {}).get("memory") or {}
    return {
        "function": entry.get("function"),
        "instruction_count": entry.get("instruction_count"),
        "code_byte_count": entry.get("code_byte_count"),
        "global_load_count": mix.get("global_load_count"),
        "global_store_count": mix.get("global_store_count"),
        "global_load_byte_count": mix.get("global_load_byte_count"),
        "global_store_byte_count": mix.get("global_store_byte_count"),
        "local_memory_count": mix.get("local_memory_count"),
        "scalar_alu_count": mix.get("scalar_alu_count"),
        "vector_alu_count": mix.get("vector_alu_count"),
        "matrix_count": mix.get("matrix_count"),
        "mfma_count": mix.get("mfma_count"),
        "wmma_count": mix.get("wmma_count"),
        "swmmac_count": mix.get("swmmac_count"),
        "dot_count": mix.get("dot_count"),
        "branch_count": mix.get("branch_count"),
        "execution_barrier_count": mix.get("execution_barrier_count"),
        "schedule_hazard_gap_count": entry.get("schedule_hazard_gap_count"),
        "allocation_spill_count": entry.get("allocation_spill_count"),
        "allocation_spill_plan_count": entry.get("allocation_spill_plan_count"),
        "materialized_spill_bytes": entry.get(
            "allocation_materialized_spill_storage_bytes"),
        "materialized_reload_bytes": entry.get(
            "allocation_materialized_reload_bytes"),
        "register_pressure_peak_live_units": entry.get(
            "register_pressure_peak_live_units"),
        "wait_plan": entry.get("wait_plan"),
        "module_source_byte_count": (econ.get("source_byte_count")
                                     or sl_mem.get("source_byte_count")),
        "module_issued_read_byte_count": econ.get("issued_read_byte_count"),
        "module_issued_write_byte_count": econ.get("issued_write_byte_count"),
        "module_dynamic_issued_read_byte_count": econ.get(
            "dynamic_issued_read_byte_count"),
        "module_dynamic_issued_write_byte_count": econ.get(
            "dynamic_issued_write_byte_count"),
        "module_packet_count": econ.get("packet_count"),
    }


# ---------------------------------------------------------------------------
# AIE2P NPU card
# ---------------------------------------------------------------------------

AIE2P_BANK_BYTES = 16384  # 16 KiB banks; compute tiles carry 4 of them (64 KiB)


def npu_card(report):
    entries = (report.get("entries") or {}).get("rows") or []
    out_entries = []
    for e in entries:
        mix = e.get("static_instruction_mix") or {}
        instr = e.get("instruction_count") or 0
        coissued = e.get("coissued_instruction_count") or 0
        out_entries.append({
            "function": e.get("function"),
            "target_config": e.get("target_config"),
            "instruction_count": instr,
            "coissued_instruction_count": coissued,
            "vliw_pack_ratio": round(coissued / instr, 3) if instr else None,
            "code_byte_count": e.get("code_byte_count"),
            "local_memory_bytes": e.get("local_memory_bytes"),
            "private_memory_bytes": e.get("private_memory_bytes"),
            "allocation_spill_count": e.get("allocation_spill_count"),
            "materialized_spill_bytes": e.get(
                "allocation_materialized_spill_storage_bytes"),
            "materialized_reload_bytes": e.get(
                "allocation_materialized_reload_bytes"),
            "schedule_hazard_gap_count": e.get("schedule_hazard_gap_count"),
            "matrix_count": mix.get("matrix_count"),
            "vector_alu_count": mix.get("vector_alu_count"),
            "scalar_alu_count": mix.get("scalar_alu_count"),
            "local_memory_count": mix.get("local_memory_count"),
            "local_read_byte_count": mix.get("local_read_byte_count"),
            "local_write_byte_count": mix.get("local_write_byte_count"),
        })

    plans = []
    for pp in report.get("pipeline_plans") or []:
        memories = []
        for m in (pp.get("memories") or {}).get("rows") or []:
            cap = m.get("capacity_byte_count") or 0
            bank_cap = m.get("bank_storage_capacity_byte_count") or 0
            max_bank = m.get("maximum_bank_storage_byte_count") or 0
            banks = (cap // AIE2P_BANK_BYTES) if cap else None
            warn = None
            if bank_cap and max_bank > bank_cap:
                warn = "bank_overflow"
            elif bank_cap and max_bank > 0.875 * bank_cap:
                warn = "bank_pressure_gt87.5%"
            if cap and (m.get("occupied_byte_count") or 0) > cap:
                warn = "tile_local_overflow"
            memories.append({
                "placement": m.get("placement"),
                "memory_index": m.get("memory_index"),
                "capacity_byte_count": cap,
                "bank_storage_capacity_byte_count": bank_cap,
                "banks_16kib": banks,
                "maximum_bank_storage_byte_count": max_bank,
                "occupied_byte_count": m.get("occupied_byte_count"),
                "high_water_byte_count": m.get("high_water_byte_count"),
                "reserved_byte_count": m.get("reserved_byte_count"),
                "warning": warn,
            })
        plans.append({
            "root": pp.get("root"),
            "realization": pp.get("realization"),
            "program_count": pp.get("program_count"),
            "worker_code_byte_count": pp.get("worker_code_byte_count"),
            "minimum_worker_code_headroom_byte_count": pp.get(
                "minimum_worker_code_headroom_byte_count"),
            "minimum_tile_local_memory_headroom_byte_count": pp.get(
                "minimum_tile_local_memory_headroom_byte_count"),
            "maximum_tile_local_memory_byte_count": pp.get(
                "maximum_tile_local_memory_byte_count"),
            "memories": memories,
        })
    return {"entries": out_entries, "pipeline_plans": plans}


# ---------------------------------------------------------------------------
# HAL profile log parser + roofline pareto join
# ---------------------------------------------------------------------------

_HAL_HEAD_RE = re.compile(r"=== NC16_HAL_PROFILE \(freq=(\d+) Hz,(.*?)\) ===")
_HAL_SPAN_RE = re.compile(
    r"Span \(last_end - first_start\):\s*([\d.]+) ms/tok \| "
    r"Sum\(dispatches\):\s*([\d.]+) ms/tok \| Gaps/barriers:\s*([\d.]+) ms/tok")
_HAL_ROW_RE = re.compile(
    r"^\s+(\S+)\s+\[(\d+)x(\d+)\]\s+n=\s*([\d.]+)\s+([\d.]+) ms/tok\s+"
    r"avg=\s*([\d.]+) us\s+max=\s*([\d.]+) us\s*$")


def parse_hal_profile(text):
    """Parse an NC16_HAL_PROFILE=1 log into header/span/per-kernel rows."""
    header = None
    span = None
    rows = []
    for line in text.splitlines():
        m = _HAL_HEAD_RE.search(line)
        if m and header is None:
            header = {"freq_hz": int(m.group(1)), "params": m.group(2).strip()}
            continue
        m = _HAL_SPAN_RE.search(line)
        if m and span is None:
            span = {"span_ms_tok": float(m.group(1)),
                    "sum_ms_tok": float(m.group(2)),
                    "gaps_ms_tok": float(m.group(3))}
            continue
        m = _HAL_ROW_RE.match(line)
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
    agg = {}
    for r in rows:
        a = agg.setdefault(r["kernel"], {"kernel": r["kernel"], "ms_tok": 0.0,
                                         "rows": 0, "max_us": 0.0})
        a["ms_tok"] += r["ms_tok"]
        a["rows"] += 1
        a["max_us"] = max(a["max_us"], r["max_us"])
    return {"header": header, "span": span, "rows": rows,
            "per_kernel": list(agg.values())}


def load_bytes_json(path):
    """Load optional physical bytes/tok map.

    Accepts a flat {kernel: bytes} map, {"kernels": {...}}, or a list of
    {"kernel": ..., "bytes_per_tok": ...} rows.
    """
    with open(path) as f:
        data = json.load(f)
    out = {}
    if isinstance(data, dict):
        if "kernels" in data and isinstance(data["kernels"], dict):
            data = data["kernels"]
        for k, v in data.items():
            if isinstance(v, (int, float)):
                out[k] = float(v)
            elif isinstance(v, dict) and "bytes_per_tok" in v:
                out[k] = float(v["bytes_per_tok"])
    elif isinstance(data, list):
        for row in data:
            if isinstance(row, dict) and "kernel" in row:
                out[row["kernel"]] = float(row.get("bytes_per_tok", 0))
    return out


def roofline_join(profile, bytes_map, ceiling_gbps, target_gbps):
    """Join ms/tok with physical bytes/tok against the DRAM ceiling.

    achieved GB/s = bytes_per_tok / ms_per_tok / 1e6
    recoverable ms/tok at target_gbps = ms_tok - bytes_per_tok/(target*1e6)
    Sorted by recoverable ms/tok descending (biggest win first).
    """
    rows = []
    for k in profile.get("per_kernel", []):
        name = k["kernel"]
        ms = k["ms_tok"]
        b = bytes_map.get(name)
        row = {"kernel": name, "ms_tok": ms, "bytes_per_tok": b,
               "grid_rows": k["rows"], "max_us": k["max_us"]}
        if b is not None and ms > 0:
            achieved = b / ms / 1e6
            row["achieved_gbps"] = round(achieved, 2)
            row["pct_ceiling"] = round(100.0 * achieved / ceiling_gbps, 1)
            floor_ms = b / (target_gbps * 1e6)
            row["floor_ms_tok_at_target"] = round(floor_ms, 4)
            row["recoverable_ms_tok"] = round(max(0.0, ms - floor_ms), 4)
        else:
            row["achieved_gbps"] = None
            row["recoverable_ms_tok"] = None
        rows.append(row)
    rows.sort(key=lambda r: (r["recoverable_ms_tok"] is None,
                             -(r["recoverable_ms_tok"] or 0)))
    return rows


# ---------------------------------------------------------------------------
# compile driver (CPU-only)
# ---------------------------------------------------------------------------

def compile_loom(loom_path, target, workdir, loom_bin, sanitizer=None,
                 dump_prescf=False, timeout=280):
    """Compile a .loom on CPU; return dict of artifact paths + rc."""
    os.makedirs(workdir, exist_ok=True)
    name = os.path.splitext(os.path.basename(loom_path))[0]
    report_path = os.path.join(workdir, name + ".report.json")
    out_path = os.path.join(workdir, name + ".hsaco")
    argv = [os.path.join(loom_bin, "loom-compile"), loom_path,
            "--target=" + target,
            "--compile-report=details",
            "--compile-report-output=" + report_path,
            "--output=" + out_path]
    if sanitizer:
        argv.append("--sanitizer=" + sanitizer)
    ir_path = None
    if dump_prescf:
        ir_path = os.path.join(workdir, name + ".prescf.ir.txt")
        argv += ["--dump-ir-before=scf-to-cfg", "--dump-ir-output=" + ir_path]
    rc, so, se = run_cmd(argv, timeout=timeout)
    return {"rc": rc, "stdout": so, "stderr": se, "report": report_path,
            "artifact": out_path, "ir": ir_path, "name": name}


def readelf_notes(hsaco_path, readelf):
    rc, so, se = run_cmd([readelf, "--notes", hsaco_path], timeout=60)
    return rc, so


def objdump_dis(hsaco_path, objdump, mcpu="gfx1151"):
    rc, so, se = run_cmd([objdump, "-d", "--mcpu=" + mcpu, hsaco_path],
                         timeout=120)
    return rc, so


# ---------------------------------------------------------------------------
# gap attribution + anti-impossible-bs analysis
# ---------------------------------------------------------------------------
# ceiling numbers are flowz13 ground truth (gpu: 250.0 GB/s proven live peak,
# 256.0 LPDDR5X-8000 nominal, 40 CUs = 160 SIMDs; npu: 32 tiles @ 1.80 GHz,
# 58.98/117.96 TF, DRAM 60.0 read / 80.0 rw GB/s); all overridable via cli
# flags. the anti-bs verdict logic lives in evaluate_ceiling():
# CEILING_PROVEN is refused unless all four gates pass with real data.


def silicon_ceilings(args):
    """Silicon ceiling config for the target family (flowz13 ground truth)."""
    target = getattr(args, "target", "") or ""
    if "aie2p" in target or "xdna" in target:
        mode = getattr(args, "npu_rw_mode", None) or "rw"
        floor_default = (XDNA2_DRAM_READ_GBPS_DEFAULT if mode == "read"
                         else XDNA2_DRAM_RW_GBPS_DEFAULT)
        return {
            "family": "xdna2",
            "tiles": XDNA2_TILES_DEFAULT,
            "clock_ghz": XDNA2_CLOCK_GHZ_DEFAULT,
            "dense_tflops": XDNA2_DENSE_TFLOPS_DEFAULT,
            "dense_nominal_tflops": XDNA2_DENSE_NOMINAL_TFLOPS_DEFAULT,
            "sparse_tflops": XDNA2_SPARSE_TFLOPS_DEFAULT,
            "sparse_nominal_tflops": XDNA2_SPARSE_NOMINAL_TFLOPS_DEFAULT,
            "compute_tflops": (getattr(args, "compute_tflops", None)
                               or XDNA2_DENSE_TFLOPS_DEFAULT),
            "dram_mode": mode,
            "dram_read_gbps": XDNA2_DRAM_READ_GBPS_DEFAULT,
            "dram_rw_gbps": XDNA2_DRAM_RW_GBPS_DEFAULT,
            "dram_floor_gbps": (getattr(args, "dram_floor_gbps", None)
                                or floor_default),
            "provenance": "flowz13 ground truth; override via flags",
        }
    cus = getattr(args, "cus", None) or GFX1151_CUS_DEFAULT
    simds = (getattr(args, "simds_per_cu", None)
             or GFX1151_SIMDS_PER_CU_DEFAULT)
    return {
        "family": "gfx1151",
        "cus": cus,
        "simds_per_cu": simds,
        "simds_total": cus * simds,
        "dram_floor_gbps": (getattr(args, "dram_floor_gbps", None)
                            or GFX1151_DRAM_FLOOR_GBPS_DEFAULT),
        "dram_nominal_gbps": GFX1151_DRAM_NOMINAL_GBPS_DEFAULT,
        "compute_tflops": getattr(args, "compute_tflops", None),
        "provenance": "flowz13 ground truth; override via flags",
    }


def parse_grid_spec(spec):
    """'FUNC=291x1' / '291x1' / 'FUNC=291' / '291' -> (func_or_None, total)."""
    if "=" in spec:
        func, rest = spec.split("=", 1)
        func = func.strip() or None
    else:
        func, rest = None, spec
    rest = rest.strip().lower().replace(" ", "")
    total = 1
    for part in rest.split("x"):
        total *= int(part)
    return func, total


def load_flops_map(value):
    """--flops-per-tok accepts a float (all kernels) or a json map path."""
    if value is None:
        return {}
    try:
        return {"*": float(value)}
    except (TypeError, ValueError):
        pass
    with open(value) as f:
        data = json.load(f)
    out = {}
    if isinstance(data, dict):
        for k, v in data.items():
            if isinstance(v, (int, float)):
                out[k] = float(v)
            elif isinstance(v, dict) and "flops_per_tok" in v:
                out[k] = float(v["flops_per_tok"])
    return out


def grid_analysis(total_wg, waves_per_wg, num_cus, simds_per_cu,
                  max_subgroups=16):
    """Grid starvation / tail-wave imbalance vs machine wave slots.

    wave_slots_per_cu   = simds_per_cu * max_subgroups (e.g. 4*16 = 64)
    resident_wgs_per_cu = wave_slots_per_cu // waves_per_wg
    capacity_wgs        = num_cus * resident_wgs_per_cu
    grid_utilization    = min(1, total_wg / capacity_wgs)  (resident fill)
    GRID-STARVED        = total_wg < num_cus (fewer wgs than CUs)
    TAIL-WAVE WASTE     = multi-pass only: final-pass underfill fraction
    """
    if not total_wg or not waves_per_wg or waves_per_wg <= 0 or not num_cus:
        return None
    wave_slots_per_cu = simds_per_cu * max_subgroups
    resident_wgs_per_cu = max(1, wave_slots_per_cu // waves_per_wg)
    capacity_wgs = num_cus * resident_wgs_per_cu
    passes = max(1, -(-total_wg // capacity_wgs))
    grid_utilization = min(1.0, total_wg / float(capacity_wgs))
    wave_utilization = min(1.0, (total_wg * waves_per_wg)
                           / float(num_cus * wave_slots_per_cu))
    starved = total_wg < num_cus
    tail_waste = None
    if passes > 1:
        tail_waste = ((passes * capacity_wgs - total_wg)
                      / float(passes * capacity_wgs))
    return {
        "total_wg": total_wg,
        "waves_per_wg": waves_per_wg,
        "wave_slots_per_cu": wave_slots_per_cu,
        "resident_wgs_per_cu": resident_wgs_per_cu,
        "capacity_wgs": capacity_wgs,
        "passes": passes,
        "grid_utilization": round(grid_utilization, 4),
        "wave_utilization": round(wave_utilization, 4),
        "grid_starved": starved,
        "grid_starved_text": ("GRID-STARVED (%d/%d CUs)" % (total_wg, num_cus))
        if starved else None,
        "tail_waste_pct": (round(100.0 * tail_waste, 1)
                           if tail_waste is not None else None),
        "tail_waste_text": ("TAIL-WAVE WASTE (%.1f%%)" % (100.0 * tail_waste))
        if (tail_waste is not None and tail_waste > 0.05) else None,
    }


def byte_amplification(report):
    """Byte amplification: low-dynamic issued bytes vs unique source bytes.

    ratio > 1 means the kernel moves more bytes than the unique bytes it
    touches (re-fetch / coalescing leak). coverage caveat: dynamic issued
    counts only exact-dynamic packets, so the ratio is a LOWER BOUND when
    unknown_dynamic_packet_count > 0.
    """
    slm = (report.get("source_low") or {}).get("memory") or {}
    if not slm:
        slm = (((report.get("economics") or {}).get("memory") or {})
               .get("source_low") or {})
    dyn_r = slm.get("dynamic_issued_read_byte_count") or 0
    dyn_w = slm.get("dynamic_issued_write_byte_count") or 0
    low_dyn = dyn_r + dyn_w
    unique = 0
    for r in slm.get("roots") or []:
        unique += (r.get("interval_envelope") or {}).get("unique_byte_count") or 0
    unique_src = "sum(roots.interval_envelope.unique_byte_count)"
    if not unique:
        unique = slm.get("source_byte_count") or 0
        unique_src = "source_byte_count (NOT unique; denominator may overcount)"
    packet_count = slm.get("packet_count") or 0
    exact = slm.get("exact_dynamic_packet_count") or 0
    unknown = slm.get("unknown_dynamic_packet_count") or 0
    coverage = (exact / float(packet_count)) if packet_count else None
    ratio = (low_dyn / float(unique)) if unique else None
    caveat = None
    if packet_count and exact < packet_count:
        caveat = ("lower bound: only %d/%d packets have exact dynamic counts "
                  "(%d unknown)" % (exact, packet_count, unknown))
    return {
        "low_dynamic_issued_bytes": low_dyn,
        "source_unique_bytes": unique,
        "source_unique_basis": unique_src,
        "ratio": round(ratio, 4) if ratio is not None else None,
        "packet_count": packet_count,
        "exact_dynamic_packet_count": exact,
        "unknown_dynamic_packet_count": unknown,
        "dynamic_coverage": (round(coverage, 4)
                             if coverage is not None else None),
        "caveat": caveat,
    }


def isa_waste_metrics(isa, narrow_flag=NARROW_LOAD_FLAG_DEFAULT,
                      waits_flag=WAITS_PER_VMEM_FLAG_DEFAULT,
                      delay_flag=DELAY_ALU_PER_100_VALU_FLAG_DEFAULT):
    """Wait-state / predication / vectorization waste from the ISA anatomy."""
    if not isa:
        return None
    vmem_loads = isa.get("vmem_load") or 0
    waits = isa.get("s_waitcnt") or 0
    valu = isa.get("valu") or 0
    delay = isa.get("s_delay_alu") or 0
    instrs = isa.get("instruction_count") or 0
    cndmask = isa.get("v_cndmask") or 0
    branch = isa.get("s_cbranch") or 0
    loads = {k: (isa.get(k) or 0) for k in isa if k.startswith("load_w")}
    total_loads = sum(loads.values())
    wide = loads.get("load_w128", 0) + loads.get("load_w256", 0)
    narrow = total_loads - wide
    narrow_ratio = (narrow / float(total_loads)) if total_loads else None
    waits_per_load = (waits / float(vmem_loads)) if vmem_loads else None
    delay_per_100 = (100.0 * delay / valu) if valu else None
    pred_share = ((cndmask + branch) / float(instrs)) if instrs else None
    flags = []
    if narrow_ratio is not None and narrow_ratio > narrow_flag:
        flags.append("UNVECTORIZED LOADS (%.0f%% of vector loads are <b128, "
                     "%d/%d)" % (100 * narrow_ratio, narrow, total_loads))
    if waits_per_load is not None and waits_per_load > waits_flag:
        flags.append("WAIT-STATE HEAVY (%.2f s_waitcnt per vmem load)"
                     % waits_per_load)
    if delay_per_100 is not None and delay_per_100 > delay_flag:
        flags.append("VALU DEPENDENCY STALLS (%.1f s_delay_alu per 100 VALU)"
                     % delay_per_100)
    return {
        "waits_per_vmem_load": (round(waits_per_load, 3)
                                if waits_per_load is not None else None),
        "delay_alu_per_100_valu": (round(delay_per_100, 2)
                                   if delay_per_100 is not None else None),
        "predication_branch_share": (round(pred_share, 4)
                                     if pred_share is not None else None),
        "narrow_load_ratio": (round(narrow_ratio, 4)
                              if narrow_ratio is not None else None),
        "wide_loads_b128_plus": wide,
        "total_vector_loads": total_loads,
        "flags": flags,
    }


def vgpr_hotspot(report, function):
    """Localize peak scheduled vgpr pressure: function/block/band/origins.

    Answers 'which loop do i edit to cross the occupancy cliff': the top
    pressure row for the function, the top live-range origins at that exact
    peak_point, and the containing schedule band (by first_packet_index).
    """
    pr = (report.get("pressure_rows") or {}).get("rows") or []
    rows = [p for p in pr if p.get("function") == function
            and p.get("register_class") == "amdgpu.vgpr"]
    if not rows:
        return None
    top = max(rows, key=lambda p: p.get("peak_live_units") or 0)
    peak_point = top.get("peak_point")
    origins = [p for p in ((report.get("pressure_origin_rows") or {})
                           .get("rows") or [])
               if p.get("function") == function
               and p.get("register_class") == "amdgpu.vgpr"
               and (peak_point is None or p.get("peak_point") == peak_point)]
    origins.sort(key=lambda p: -(p.get("live_units") or 0))
    bands = [b for b in ((report.get("schedule_band_summary_rows") or {})
                         .get("rows") or []) if b.get("function") == function]
    bands.sort(key=lambda b: b.get("first_packet_index") or 0)
    band = None
    if peak_point is not None:
        for i, b in enumerate(bands):
            start = b.get("first_packet_index") or 0
            end = (bands[i + 1].get("first_packet_index")
                   if i + 1 < len(bands) else None)
            if start <= peak_point and (end is None or peak_point < end):
                band = b
                break
    return {
        "function": function,
        "peak_live_units": top.get("peak_live_units"),
        "peak_live_values": top.get("peak_live_values"),
        "peak_point": peak_point,
        "peak_block": top.get("peak_block"),
        "peak_operation": top.get("peak_operation"),
        "top_origins": [{k: o.get(k) for k in (
            "origin_operation", "semantic_tag", "sample_value", "live_units")}
            for o in origins[:3]],
        "band": ({"block": band.get("block"),
                  "block_index": band.get("block_index"),
                  "first_packet_index": band.get("first_packet_index"),
                  "band_count": band.get("band_count"),
                  "origin_operation": band.get("origin_operation"),
                  "semantic_tag": band.get("semantic_tag"),
                  "sample_value": band.get("sample_value")} if band else None),
    }


def determine_bound(flops_per_tok, bytes_per_tok, compute_tflops,
                    dram_floor_gbps):
    """Bound hypothesis: machine balance = compute_tf*1e12/(floor*1e9) flop/B."""
    if (flops_per_tok and bytes_per_tok and compute_tflops
            and dram_floor_gbps):
        intensity = flops_per_tok / float(bytes_per_tok)
        balance = compute_tflops * 1e12 / (dram_floor_gbps * 1e9)
        return "compute" if intensity > balance else "dram"
    if bytes_per_tok and not flops_per_tok:
        return "dram"
    if flops_per_tok and not bytes_per_tok:
        return "compute"
    return "unknown"


def evaluate_ceiling(m, dram_pct=CEILING_DRAM_PCT_DEFAULT,
                     compute_pct=CEILING_COMPUTE_PCT_DEFAULT,
                     byte_amp_max=CEILING_BYTE_AMP_MAX_DEFAULT,
                     grid_util_min=CEILING_GRID_UTIL_MIN_DEFAULT):
    """The mandatory no-BS ceiling verdict.

    CEILING_PROVEN is emitted only when ALL gates hold with real data:
      (a) achieved >= dram_pct% of the DRAM floor (or >= compute_pct% of
          compute peak when compute-bound),
      (b) byte amplification <= byte_amp_max,
      (c) grid utilization >= grid_util_min,
      (d) spills == 0 and hazards == 0.
    Any gate False  -> PROVEN_HEADROOM (a concrete, fixable leak exists).
    No gate False but some unknown -> UNPROVEN_INSUFFICIENT_DATA (honest
    third state: missing data must never be read as a ceiling proof).
    """
    gates = {}
    ach_tf = m.get("achieved_tflops")
    if ach_tf is None and m.get("flops_per_tok") and m.get("ms_tok"):
        ach_tf = m["flops_per_tok"] / (m["ms_tok"] * 1e-3) / 1e12
    if (m.get("bound") == "compute" and ach_tf is not None
            and m.get("compute_tflops")):
        req = compute_pct / 100.0 * m["compute_tflops"]
        ok = ach_tf >= req
        gates["a"] = {"kind": "compute", "pass": ok,
                      "detail": "%.2f/%.2f TF (%.1f%% of peak)"
                                % (ach_tf, req, 100.0 * ach_tf
                                   / m["compute_tflops"])}
    elif m.get("achieved_gbps") is not None and m.get("dram_floor_gbps"):
        ach = m["achieved_gbps"]
        fl = m["dram_floor_gbps"]
        if ach > fl * 1.02:
            gates["a"] = {"kind": "dram", "pass": None,
                          "detail": "achieved %.1f GB/s EXCEEDS the %.1f "
                                    "GB/s floor; bytes map likely overcounts, "
                                    "ceiling claim invalid" % (ach, fl)}
        else:
            req = dram_pct / 100.0 * fl
            gates["a"] = {"kind": "dram", "pass": ach >= req,
                          "detail": "%.1f/%.1f GB/s (%.1f%% of floor)"
                                    % (ach, req, 100.0 * ach / fl)}
    else:
        gates["a"] = {"kind": m.get("bound") or "unknown", "pass": None,
                      "detail": "no achieved metric (need --profile-log + "
                                "--bytes-json, or --flops-per-tok)"}
    if m.get("byte_amp") is not None:
        gates["b"] = {"pass": m["byte_amp"] <= byte_amp_max,
                      "detail": "%.2f vs max %.2f" % (m["byte_amp"],
                                                     byte_amp_max)}
    else:
        gates["b"] = {"pass": None,
                      "detail": "no byte-amplification data (need compile "
                                "report source_low)"}
    if m.get("grid_utilization") is not None:
        gates["c"] = {"pass": m["grid_utilization"] >= grid_util_min,
                      "detail": "%.2f vs min %.2f" % (m["grid_utilization"],
                                                     grid_util_min)}
    else:
        gates["c"] = {"pass": None,
                      "detail": "no grid data (need --grid or --profile-log)"}
    if m.get("spills") is not None and m.get("hazards") is not None:
        gates["d"] = {"pass": (m["spills"] == 0 and m["hazards"] == 0),
                      "detail": "spills=%s hazards=%s"
                                % (m["spills"], m["hazards"])}
    else:
        gates["d"] = {"pass": None,
                      "detail": "no spill/hazard data (need compile report)"}
    failed = sorted(k for k, v in gates.items() if v["pass"] is False)
    unknown = sorted(k for k, v in gates.items() if v["pass"] is None)
    if failed:
        verdict = "PROVEN_HEADROOM"
    elif unknown:
        verdict = "UNPROVEN_INSUFFICIENT_DATA"
    else:
        verdict = "CEILING_PROVEN"
    return {"verdict": verdict, "gates": gates, "failed": failed,
            "unknown": unknown, "bound": m.get("bound") or "unknown"}


def falsification_recipe(m, ceil):
    """Concrete ablation that would falsify the current bound hypothesis."""
    bound = m.get("bound") or "unknown"
    floor = m.get("dram_floor_gbps") or ceil.get("dram_floor_gbps")
    b = m.get("bytes_per_tok")
    if bound == "dram" and b and floor:
        floor_ms = b / (floor * 1e6)
        return ("(dram-bound hypothesis) keep the exact same byte stream but "
                "stub the decode ALU (alias weight/state pointers to one "
                "tile, or nop the VALU chain). if wall ms/tok does not drop "
                "to <= %.3f ms (the %.1f GB/s floor time for %s B/tok), the "
                "kernel is NOT dram-bound; if it drops far below, compute "
                "was co-limiting." % (floor_ms, floor, b))
    if bound == "compute":
        fl = m.get("flops_per_tok")
        peak = m.get("compute_tflops") or ceil.get("dense_tflops")
        if fl and peak:
            peak_ms = fl / (peak * 1e12) * 1e3
            return ("(compute-bound hypothesis) alias all weight pointers to "
                    "a single cacheline to kill dram traffic. if ms/tok does "
                    "not drop to <= %.3f ms (the %.2f TF peak time for %s "
                    "flops/tok), the kernel is NOT compute-bound."
                    % (peak_ms, peak, fl))
    return ("no bytes/flops data yet - capture --bytes-json (physical "
            "bytes/tok) and optionally --flops-per-tok first; until then no "
            "bound claim is falsifiable and CEILING_PROVEN is refused.")


def attack_vectors(card, ctx, limit=3):
    """Top-N concrete attack vectors, ranked by class then impact:
    class 0 = recoverable ms/tok (roofline), class 1 = gate failures,
    class 2 = advisory ISA/occupancy leaks. Each references the exact
    resource/block/ISA leak."""
    thr = ctx.get("thresholds") or {}
    ceil = ctx.get("ceilings") or {}
    floor = ceil.get("dram_floor_gbps")
    cands = []
    for r in ctx.get("rows") or []:
        rec = r.get("recoverable_ms_tok")
        if rec:
            cands.append({"cls": 0, "score": rec, "text":
                          "%s: %.1f GB/s (%.1f%% of %.1f GB/s floor); closing "
                          "the gap recovers %.3f ms/tok"
                          % (r.get("kernel"), r.get("achieved_gbps") or 0.0,
                             r.get("pct_ceiling") or 0.0, floor or 0.0, rec)})
    ba = ctx.get("byte_amp") or {}
    ratio = ba.get("ratio")
    if ratio is not None and ratio > thr.get("byte_amp_max",
                                             CEILING_BYTE_AMP_MAX_DEFAULT):
        caveat = (" [%s]" % ba["caveat"]) if ba.get("caveat") else ""
        cands.append({"cls": 1, "score": ratio, "text":
                      "byte amplification %.2fx unique bytes (%d B low-dynamic "
                      "issued vs %d B unique)%s: RE-FETCH/COALESCING LEAK - "
                      "not at the memory floor; attack data reuse and "
                      "coalescing first"
                      % (ratio, ba.get("low_dynamic_issued_bytes") or 0,
                         ba.get("source_unique_bytes") or 0, caveat)})
    for func, ga in (ctx.get("grids") or {}).items():
        if ga.get("grid_starved"):
            cands.append({"cls": 1, "score": 1.0, "text":
                          "%s: GRID-STARVED (%d/%d CUs) - raise workgroups "
                          "per dispatch or fuse dispatches"
                          % (func, ga["total_wg"], ceil.get("cus") or 0)})
        elif (ga.get("grid_utilization") is not None
              and ga["grid_utilization"] < thr.get("grid_util_min", 0.90)):
            cands.append({"cls": 1, "score": 1.0 - ga["grid_utilization"],
                          "text":
                          "%s: grid utilization %.1f%% (below %.0f%% gate): "
                          "%d wgs vs %d resident-wg capacity (%d pass(es)); "
                          "enlarge the grid or shrink the workgroup"
                          % (func, 100 * ga["grid_utilization"],
                             100 * thr.get("grid_util_min", 0.90),
                             ga["total_wg"], ga["capacity_wgs"],
                             ga["passes"])})
        if ga.get("tail_waste_text"):
            cands.append({"cls": 1,
                          "score": (ga.get("tail_waste_pct") or 0) / 100.0,
                          "text": "%s: %s - pad the grid to a multiple of %d "
                                  "wgs" % (func, ga["tail_waste_text"],
                                           ga["capacity_wgs"])})
    for ce in card.get("entries") or []:
        occ = ce.get("occupancy") or {}
        eco = ce.get("economics") or {}
        func = occ.get("function")
        hs = ce.get("hotspot") or {}
        spot = ""
        if hs:
            origins = hs.get("top_origins") or []
            o0 = origins[0] if origins else {}
            spot = (" (peak vgpr at block %s point %s: %s '%s' %s units)"
                    % (hs.get("peak_block"), hs.get("peak_point"),
                       o0.get("origin_operation"), o0.get("sample_value"),
                       o0.get("live_units")))
        if eco.get("allocation_spill_count"):
            cands.append({"cls": 1,
                          "score": float(eco["allocation_spill_count"]),
                          "text": "%s: %d spills (%s materialized)%s - cut "
                                  "live ranges at the hotspot"
                                  % (func, eco["allocation_spill_count"],
                                     _fmt_bytes(eco.get(
                                         "materialized_spill_bytes")), spot)})
        if eco.get("schedule_hazard_gap_count"):
            cands.append({"cls": 1,
                          "score": float(eco["schedule_hazard_gap_count"]),
                          "text": "%s: %d schedule hazards - rework the "
                                  "dependency chain%s"
                                  % (func, eco["schedule_hazard_gap_count"],
                                     spot)})
        for r in occ.get("resources") or []:
            cut = r.get("cut")
            if cut and not r.get("capped"):
                cands.append({"cls": 2, "score": float(cut["units"]), "text":
                              "%s: cut %d %s -> %d waves/simd (from %d)%s"
                              % (func, cut["units"], r["name"].split(".")[-1],
                                 cut["new_tier"],
                                 occ.get("resident_subgroups_per_simd"), spot)})
        waste = ce.get("waste") or {}
        for fl in waste.get("flags") or []:
            score = (waste.get("narrow_load_ratio")
                     or waste.get("waits_per_vmem_load") or 0.0)
            cands.append({"cls": 2, "score": float(score),
                          "text": "%s: %s" % (func, fl)})
    cands.sort(key=lambda c: (c["cls"], -c["score"]))
    return [{"rank": i, "cls": c["cls"], "text": c["text"]}
            for i, c in enumerate(cands[:limit], 1)]


def analyze_gaps(card, args, profile=None, roof_rows=None):
    """Join card + profile + grid specs into the gap-attribution context.

    Attaches per-row ceiling verdicts, the overall verdict, top attack
    vectors and the falsification recipe. Also writes the byte-amp leak flag
    back into card['byte_amp'] so text rendering sees it.
    """
    g = lambda name, default: getattr(args, name, default)
    ceil = silicon_ceilings(args)
    dram_pct = (g("ceiling_npu_dram_pct", CEILING_NPU_DRAM_PCT_DEFAULT)
                if ceil.get("family") == "xdna2"
                else g("ceiling_dram_pct", CEILING_DRAM_PCT_DEFAULT))
    thr = {
        "dram_pct": dram_pct,
        "compute_pct": g("ceiling_compute_pct", CEILING_COMPUTE_PCT_DEFAULT),
        "byte_amp_max": g("max_byte_amp", CEILING_BYTE_AMP_MAX_DEFAULT),
        "byte_amp_flag": g("byte_amp_flag", BYTE_AMP_FLAG_DEFAULT),
        "grid_util_min": g("min_grid_util", CEILING_GRID_UTIL_MIN_DEFAULT),
        "narrow_flag": g("narrow_load_flag", NARROW_LOAD_FLAG_DEFAULT),
    }
    ctx = {"ceilings": ceil, "thresholds": thr, "grids": {}, "rows": [],
           "byte_amp": card.get("byte_amp"),
           "is_npu": bool(card.get("is_npu"))}
    ba = ctx.get("byte_amp")
    if ba and ba.get("ratio") is not None:
        ba = dict(ba)
        ba["flag"] = ba["ratio"] > thr["byte_amp_flag"]
        ba["flag_text"] = ("RE-FETCH / COALESCING LEAK (%.2fx unique bytes) - "
                           "NOT at memory floor!" % ba["ratio"]) if ba["flag"] \
            else None
        ctx["byte_amp"] = ba
        card["byte_amp"] = ba
    grid_specs = {}
    for spec in (g("grid", None) or []):
        func, total = parse_grid_spec(spec)
        grid_specs[func] = total
    prof_grid = {}
    if profile:
        for r in profile.get("rows") or []:
            prof_grid.setdefault(r["kernel"], r["grid_x"] * r["grid_y"])
    entries = card.get("entries") or []
    if not card.get("is_npu"):
        for ce in entries:
            occ = ce.get("occupancy") or {}
            func = occ.get("function")
            wg = occ.get("workgroup_size") or {}
            flat = wg.get("flat")
            sub = occ.get("subgroup_size")
            waves_per_wg = (flat // sub) if (flat and sub) else None
            total = grid_specs.get(func)
            if total is None and None in grid_specs:
                total = grid_specs[None]
            source = "--grid"
            if total is None:
                total = prof_grid.get(func)
                source = "profile-log"
            if total is None:
                continue
            ga = grid_analysis(total, waves_per_wg,
                               ceil.get("cus") or GFX1151_CUS_DEFAULT,
                               ceil.get("simds_per_cu")
                               or GFX1151_SIMDS_PER_CU_DEFAULT,
                               occ.get("max_subgroups_per_simd") or 16)
            if ga:
                ga["function"] = func
                ga["source"] = source
                ctx["grids"][func] = ga
    flops_map = load_flops_map(g("flops_per_tok", None))
    entry_by_name = {(ce.get("occupancy") or {}).get("function"): ce
                     for ce in entries}
    for r in (roof_rows or []):
        name = r["kernel"]
        ce = entry_by_name.get(name)
        eco = (ce or {}).get("economics") or {}
        m = {
            "kernel": name,
            "ms_tok": r.get("ms_tok"),
            "bytes_per_tok": r.get("bytes_per_tok"),
            "achieved_gbps": r.get("achieved_gbps"),
            "pct_ceiling": r.get("pct_ceiling"),
            "recoverable_ms_tok": r.get("recoverable_ms_tok"),
            "dram_floor_gbps": ceil.get("dram_floor_gbps"),
            "flops_per_tok": flops_map.get(name, flops_map.get("*")),
            "compute_tflops": ceil.get("compute_tflops"),
            "byte_amp": (ctx.get("byte_amp") or {}).get("ratio"),
            "grid_utilization": (ctx["grids"].get(name) or {}).get(
                "grid_utilization"),
            "spills": eco.get("allocation_spill_count"),
            "hazards": eco.get("schedule_hazard_gap_count"),
        }
        m["bound"] = determine_bound(m["flops_per_tok"], m["bytes_per_tok"],
                                     m["compute_tflops"],
                                     m["dram_floor_gbps"])
        m["verdict"] = evaluate_ceiling(
            m, thr["dram_pct"], thr["compute_pct"], thr["byte_amp_max"],
            thr["grid_util_min"])
        m["grid"] = ctx["grids"].get(name)
        ctx["rows"].append(m)
    if not ctx["rows"]:
        # static-only context: no achieved metric; gates b/c/d from report+grid
        if card.get("is_npu"):
            npu_entries = (card.get("npu") or {}).get("entries") or []
            spills = (sum(e.get("allocation_spill_count") or 0
                          for e in npu_entries) if npu_entries else None)
            hazards = (sum(e.get("schedule_hazard_gap_count") or 0
                           for e in npu_entries) if npu_entries else None)
        elif entries:
            spills = sum((ce.get("economics") or {}).get(
                "allocation_spill_count") or 0 for ce in entries)
            hazards = sum((ce.get("economics") or {}).get(
                "schedule_hazard_gap_count") or 0 for ce in entries)
        else:
            spills = hazards = None
        utils = [x["grid_utilization"] for x in ctx["grids"].values()]
        m = {
            "kernel": "(module)",
            "ms_tok": None, "bytes_per_tok": None, "achieved_gbps": None,
            "dram_floor_gbps": ceil.get("dram_floor_gbps"),
            "flops_per_tok": flops_map.get("*"),
            "compute_tflops": ceil.get("compute_tflops"),
            "byte_amp": (ctx.get("byte_amp") or {}).get("ratio"),
            "grid_utilization": min(utils) if utils else None,
            "spills": spills, "hazards": hazards,
        }
        m["bound"] = determine_bound(m["flops_per_tok"], m["bytes_per_tok"],
                                     m["compute_tflops"],
                                     m["dram_floor_gbps"])
        m["verdict"] = evaluate_ceiling(
            m, thr["dram_pct"], thr["compute_pct"], thr["byte_amp_max"],
            thr["grid_util_min"])
        ctx["rows"].append(m)
        ctx["static_only"] = True
    vs = [r["verdict"]["verdict"] for r in ctx["rows"]]
    if any(v == "PROVEN_HEADROOM" for v in vs):
        overall = "PROVEN_HEADROOM"
    elif vs and all(v == "CEILING_PROVEN" for v in vs):
        overall = "CEILING_PROVEN"
    else:
        overall = "UNPROVEN_INSUFFICIENT_DATA"
    ctx["overall_verdict"] = overall
    ctx["failed_gates"] = sorted({k for r in ctx["rows"]
                                  for k, v in r["verdict"]["gates"].items()
                                  if v["pass"] is False})
    ctx["unknown_gates"] = sorted({k for r in ctx["rows"]
                                   for k, v in r["verdict"]["gates"].items()
                                   if v["pass"] is None})
    primary = max(ctx["rows"], key=lambda r: r.get("recoverable_ms_tok") or 0)
    ctx["primary"] = primary
    ctx["falsification"] = falsification_recipe(primary, ceil)
    ctx["attacks"] = attack_vectors(card, ctx, limit=3)
    return ctx


def _ceilings_line(ceil):
    if ceil.get("family") == "xdna2":
        return ("%d tiles @ %.2f GHz = %.2f TF dense (%.0f nominal) / %.2f TF "
                "2:4 sparse (%.0f nominal) | npu dram floor %.2f GB/s (%s "
                "mode: read %.1f / rw %.1f)"
                % (ceil.get("tiles"), ceil.get("clock_ghz"),
                   ceil.get("dense_tflops"),
                   ceil.get("dense_nominal_tflops") or 0,
                   ceil.get("sparse_tflops"),
                   ceil.get("sparse_nominal_tflops") or 0,
                   ceil.get("dram_floor_gbps"), ceil.get("dram_mode") or "rw",
                   ceil.get("dram_read_gbps") or 0,
                   ceil.get("dram_rw_gbps") or 0))
    return ("dram floor %.1f GB/s (nominal %.0f) | %d CUs = %d SIMDs | "
            "compute peak %s TF"
            % (ceil.get("dram_floor_gbps"), ceil.get("dram_nominal_gbps") or 0,
               ceil.get("cus") or 0, ceil.get("simds_total") or 0,
               ceil.get("compute_tflops") or "n/a"))


def render_verdict_text(card, ctx):
    """Full anti-bs verdict section for the normal card output."""
    L = []
    a = L.append
    ceil = ctx.get("ceilings") or {}
    a("=== anti-bs ceiling verdict (gap attribution) ===")
    a("ceilings [%s]: %s" % (ceil.get("provenance"), _ceilings_line(ceil)))
    ba = ctx.get("byte_amp") or {}
    if ba.get("ratio") is not None:
        line = ("byte amplification: %.2fx unique (%d B low-dynamic issued vs "
                "%d B unique, basis: %s)" % (ba["ratio"],
                                             ba.get("low_dynamic_issued_bytes")
                                             or 0, ba.get("source_unique_bytes")
                                             or 0, ba.get("source_unique_basis")))
        if ba.get("caveat"):
            line += " [%s]" % ba["caveat"]
        a(line)
        if ba.get("flag_text"):
            a("  LEAK FLAG: %s" % ba["flag_text"])
    for func, ga in (ctx.get("grids") or {}).items():
        flags = " ".join(x for x in (ga.get("grid_starved_text"),
                                     ga.get("tail_waste_text")) if x)
        a("grid %s: util=%.1f%% (%d/%d resident wgs, %d pass(es), source %s)%s"
          % (func, 100 * ga["grid_utilization"], ga["total_wg"],
             ga["capacity_wgs"], ga["passes"], ga.get("source"),
             (" | " + flags) if flags else ""))
    a("gates per row (a=achieved-vs-ceiling b=byte-amp c=grid-util "
      "d=spills/hazards):")
    for r in ctx.get("rows") or []:
        v = r.get("verdict") or {}
        gs = []
        for k in ("a", "b", "c", "d"):
            g2 = (v.get("gates") or {}).get(k) or {}
            p = g2.get("pass")
            tag = "PASS" if p is True else ("FAIL" if p is False else "?")
            gs.append("%s=%s(%s)" % (k, tag, g2.get("detail")))
        a("  %s: %s | %s" % (r.get("kernel"), v.get("verdict"),
                             " ".join(gs)))
    a("overall verdict: %s (failed gates: %s; unknown gates: %s)"
      % (ctx.get("overall_verdict"),
         ",".join(ctx.get("failed_gates") or []) or "-",
         ",".join(ctx.get("unknown_gates") or []) or "-"))
    a("top-3 attack vectors (ranked by recoverable ms, then gate failures, "
      "then advisory leaks):")
    for atk in ctx.get("attacks") or []:
        a("  %d. %s" % (atk["rank"], atk["text"]))
    if not ctx.get("attacks"):
        a("  (none: no recoverable ms, gate failures or advisory leaks found)")
    a("falsification: %s" % (ctx.get("falsification") or ""))
    a("rule: never claim 'at roofline / impossible' unless the overall "
      "verdict is CEILING_PROVEN or the falsification ablation above was "
      "executed live.")
    return "\n".join(L)


def render_agent_block(card, ctx):
    """Compact ~25-line markdown block optimized for pasting into an LLM
    prompt: verdict, cliffs, top-3 leaks, falsification test, gate summary.
    Per-entry ISA leak dumps and hotspot detail live in the full card; the
    attack-vector texts reference the exact block/point/origin."""
    L = []
    a = L.append
    ceil = ctx.get("ceilings") or {}
    a("## loom kernel agent block (anti-impossible-bs)")
    a("source: %s | target: %s/%s"
      % (os.path.basename(card.get("source") or "?"),
         card.get("target_family"), card.get("target_key")))
    a("verdict: %s | failed gates: %s | unknown gates: %s"
      % (ctx.get("overall_verdict"),
         ",".join(ctx.get("failed_gates") or []) or "-",
         ",".join(ctx.get("unknown_gates") or []) or "-"))
    a("ceilings (flowz13 ground truth): %s" % _ceilings_line(ceil))
    entries = card.get("entries") or []

    def _sev(ce):
        occ = ce.get("occupancy") or {}
        has_cut = any(r.get("cut") and not r.get("capped")
                      for r in occ.get("resources") or [])
        return (0 if has_cut else 1,
                occ.get("resident_subgroups_per_simd") or 0)

    shown = 0
    for ce in sorted(entries, key=_sev)[:5]:
        occ = ce.get("occupancy") or {}
        cut = next((r["cut"] for r in occ.get("resources") or []
                    if r.get("cut") and not r.get("capped")), None)
        a("occ %s: vgpr=%s sgpr=%s lds=%s waves/simd=%s (%s%%) limiting=%s%s"
          % (occ.get("function"), occ.get("vgpr_final"),
             occ.get("sgpr_final"), _fmt_bytes(occ.get("lds_bytes")),
             occ.get("resident_subgroups_per_simd"),
             occ.get("occupancy_percent"), occ.get("limiting_resource"),
             (" | cliff: cut %d -> %d waves/simd" % (cut["units"],
                                                     cut["new_tier"]))
             if cut else ""))
        shown += 1
    if len(entries) > shown:
        a("... %d more entries (full card has all, incl. per-entry ISA "
          "leaks and vgpr hotspots)" % (len(entries) - shown))
    ba = ctx.get("byte_amp") or {}
    if ba.get("ratio") is not None:
        line = ("byte-amp: %.2fx unique (%d B issued vs %d B unique)"
                % (ba["ratio"], ba.get("low_dynamic_issued_bytes") or 0,
                   ba.get("source_unique_bytes") or 0))
        if ba.get("caveat"):
            line += " [%s]" % ba["caveat"]
        if ba.get("flag_text"):
            line += " -> " + ba["flag_text"]
        a(line)
    for func, ga in list((ctx.get("grids") or {}).items())[:3]:
        flags = " ".join(x for x in (ga.get("grid_starved_text"),
                                     ga.get("tail_waste_text")) if x)
        a("grid %s: util=%.1f%% (%d/%d wgs, %d pass(es))%s"
          % (func, 100 * ga["grid_utilization"], ga["total_wg"],
             ga["capacity_wgs"], ga["passes"],
             (" | " + flags) if flags else ""))
    rows = ctx.get("rows") or []
    for r in rows[:5]:
        v = r.get("verdict") or {}
        ach = ("achieved=%s GB/s, " % r.get("achieved_gbps")
               if r.get("achieved_gbps") is not None else "")
        a("row %s: %s (bound=%s, %sfailed=%s)"
          % (r.get("kernel"), v.get("verdict"), v.get("bound"), ach,
             ",".join(v.get("failed") or []) or "-"))
    if len(rows) > 5:
        a("... %d more rows (full card has all)" % (len(rows) - 5))
    a("top-3 attack vectors:")
    for atk in ctx.get("attacks") or []:
        a("%d. %s" % (atk["rank"], atk["text"]))
    a("falsification: %s" % (ctx.get("falsification") or ""))
    a("rule: never claim 'at roofline / impossible' unless verdict is "
      "CEILING_PROVEN or the falsification ablation above was executed live.")
    return "\n".join(L)


# ---------------------------------------------------------------------------
# card assembly
# ---------------------------------------------------------------------------

def load_side(path, args, workdir=None):
    """Load one side (report json / hsaco / loom / objdump txt) into a dict."""
    side = {"path": path, "report": None, "notes": None, "isa": None,
            "skipped": [], "compile": None, "_workdir": None}
    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        side["report"], side["skipped"] = load_report(
            path, include_keys=args.include_key)
    elif ext == ".hsaco":
        rc, notes_text = readelf_notes(path, args.readelf)
        if rc == 0:
            side["notes"] = parse_notes(notes_text)
        if args.isa:
            rc, dis = objdump_dis(path, args.objdump, args.mcpu)
            if rc == 0:
                side["isa"] = parse_objdump(dis)
    elif ext == ".loom":
        own = workdir is None
        if own:
            workdir = tempfile.mkdtemp(prefix="loomcard_")
            side["_workdir"] = workdir
        comp = compile_loom(path, args.target, workdir, args.loom_bin,
                            sanitizer=args.sanitizer,
                            dump_prescf=args.ir_gate)
        side["compile"] = comp
        if comp["rc"] == 0 and os.path.exists(comp["report"]):
            side["report"], side["skipped"] = load_report(
                comp["report"], include_keys=args.include_key)
            rc, notes_text = readelf_notes(comp["artifact"], args.readelf)
            if rc == 0:
                side["notes"] = parse_notes(notes_text)
            if args.isa:
                rc, dis = objdump_dis(comp["artifact"], args.objdump,
                                      args.mcpu)
                if rc == 0:
                    side["isa"] = parse_objdump(dis)
    elif ext == ".txt":
        with open(path) as f:
            text = f.read()
        if args.notes_text:
            with open(args.notes_text) as f:
                side["notes"] = parse_notes(f.read())
        side["isa"] = parse_objdump(text)
    else:
        raise SystemExit("unsupported input extension: %s" % path)
    return side


def build_card(side, args):
    report = side.get("report") or {}
    card = {
        "source": side["path"],
        "kind": report.get("kind"),
        "schema_version": report.get("schema_version"),
        "mode": report.get("mode"),
        "status": report.get("status"),
        "target_family": report.get("target_family"),
        "target_key": report.get("target_key"),
        "backend": report.get("backend"),
        "artifact_kind": report.get("artifact_kind"),
        "artifact_format": report.get("artifact_format"),
        "artifact_size": report.get("artifact_size"),
        "skipped_spans": side.get("skipped"),
        "compile": ({k: v for k, v in (side.get("compile") or {}).items()
                     if k in ("rc", "name")} or None),
    }
    is_npu = (report.get("target_family") or "") == "amd.xdna.aie2p"
    card["is_npu"] = is_npu

    constraints = (report.get("residency_constraints") or {}).get("rows") or []
    entries = (report.get("entries") or {}).get("rows") or []
    notes = side.get("notes") or {}
    isa = side.get("isa") or {}

    if is_npu:
        card["npu"] = npu_card(report)
        card["byte_amp"] = byte_amplification(report)
        return card

    card_entries = []
    for e in entries:
        fname = e.get("function")
        ce = {
            "occupancy": entry_occupancy(e, constraints),
            "economics": entry_economics(e, report),
            "notes": notes.get(fname),
            "isa": isa.get(fname),
            "waste": isa_waste_metrics(
                isa.get(fname),
                narrow_flag=getattr(args, "narrow_load_flag",
                                    NARROW_LOAD_FLAG_DEFAULT),
                waits_flag=getattr(args, "waits_per_vmem_flag",
                                   WAITS_PER_VMEM_FLAG_DEFAULT),
                delay_flag=getattr(args, "delay_alu_flag",
                                   DELAY_ALU_PER_100_VALU_FLAG_DEFAULT)),
            "hotspot": vgpr_hotspot(report, fname),
        }
        n = notes.get(fname) or {}
        tr = e.get("target_resources") or {}
        xcheck = {}
        if n.get("vgpr_count") is not None and tr.get("vector"):
            rep = tr["vector"].get("final", {}).get("register_count")
            xcheck["vgpr"] = (n.get("vgpr_count"), rep,
                              n.get("vgpr_count") == rep)
        if n.get("sgpr_count") is not None and tr.get("scalar"):
            rep = tr["scalar"].get("final", {}).get("register_count")
            xcheck["sgpr"] = (n.get("sgpr_count"), rep,
                              n.get("sgpr_count") == rep)
        if n.get("group_segment_fixed_size") is not None:
            xcheck["lds"] = (n.get("group_segment_fixed_size"),
                             e.get("local_memory_bytes"),
                             n.get("group_segment_fixed_size")
                             == e.get("local_memory_bytes"))
        if n.get("wavefront_size") is not None:
            xcheck["wavefront_size"] = (n.get("wavefront_size"),
                                        tr.get("subgroup_size"),
                                        n.get("wavefront_size")
                                        == tr.get("subgroup_size"))
        ce["notes_xcheck"] = xcheck
        if ce["isa"] and e.get("code_byte_count") is not None:
            ce["isa_code_bytes_xcheck"] = (
                ce["isa"]["code_bytes"], e.get("code_byte_count"),
                ce["isa"]["code_bytes"] == e.get("code_byte_count"))
        card_entries.append(ce)
    card["entries"] = card_entries
    card["byte_amp"] = byte_amplification(report)

    bands = (report.get("schedule_band_summary_rows") or {}).get("rows") or []
    card["schedule_band_summary_row_count"] = len(bands)
    return card


# ---------------------------------------------------------------------------
# text rendering
# ---------------------------------------------------------------------------

def _fmt_bytes(n):
    if n is None:
        return "n/a"
    if n >= 1 << 20:
        return "%.2f MiB" % (n / (1 << 20))
    if n >= 1024:
        return "%.1f KiB" % (n / 1024)
    return "%d B" % n


def render_text(card, args):
    L = []
    a = L.append
    a("=== loom kernel card: %s ===" % card["source"])
    st = card.get("status") or {}
    a("target: %s/%s via %s | status: %s (%s) | artifact: %s %s (%s)" % (
        card.get("target_family"), card.get("target_key"), card.get("backend"),
        st.get("name"), st.get("code"), card.get("artifact_kind"),
        card.get("artifact_format"), _fmt_bytes(card.get("artifact_size"))))
    if card.get("compile"):
        a("compile: rc=%s (cpu-only, env scrubbed)" % card["compile"]["rc"])
    for key, mb in card.get("skipped_spans") or []:
        a("note: report span '%s' skipped (%.1f MB detail rows)" % (key, mb))
    a("")

    if card.get("is_npu"):
        _render_npu(card, a)
        return "\n".join(L)

    for ce in card.get("entries", []):
        occ = ce["occupancy"]
        eco = ce["economics"]
        a("--- entry %s ---" % occ["function"])
        wg = occ["workgroup_size"] or {}
        a("launch: wg=(%s,%s,%s) flat=%s | wavefront=%s | max waves/simd=%s"
          % (wg.get("x"), wg.get("y"), wg.get("z"), wg.get("flat"),
             occ["subgroup_size"], occ["max_subgroups_per_simd"]))
        a("occupancy: %s waves/simd resident (%s%%) | limiting: %s | "
          "vgpr=%s (sched %s) sgpr=%s (sched %s) lds=%s private=%s"
          % (occ["resident_subgroups_per_simd"], occ["occupancy_percent"],
             occ["limiting_resource"], occ["vgpr_final"],
             occ["vgpr_scheduled_pressure"], occ["sgpr_final"],
             occ["sgpr_scheduled_pressure"], _fmt_bytes(occ["lds_bytes"]),
             _fmt_bytes(occ["private_bytes"])))
        for r in occ["resources"]:
            if r["kind"] == "fixed_limit":
                a("  resource %-22s fixed_limit tier=%s" % (
                    r["name"], r["independent_tier_report"]))
                continue
            a("  resource %-22s units=%-6s rounded=%-6s pool=%-7s gran=%-4s "
              "tier=%s (report %s)%s" % (
                  r["name"], r["units"], r["rounded_units"], r["pool_units"],
                  r["allocation_granularity"], r["tier_calc"],
                  r["independent_tier_report"],
                  " LIMITING" if r["limiting_report"] else ""))
            if r["cut"]:
                a("    cliff: cut %d %s -> %d waves/simd" % (
                    r["cut"]["units"], r["name"].split(".")[-1],
                    r["cut"]["new_tier"]))
            elif r["cut_note"] == "capped_at_max_waves":
                a("    cliff: capped at max_waves; cuts gain 0 waves/simd")
            if r["add"]:
                a("    cliff: add %d %s (at %d) -> drops to %d waves/simd" % (
                    r["add"]["units"], r["name"].split(".")[-1],
                    r["add"]["cliff_units"], r["add"]["new_tier"]))
        for mm in occ["tier_mismatches"]:
            a("  WARNING tier mismatch %s: report=%s calc=%s" % (
                mm["resource"], mm["report"], mm["calc"]))
        cx = occ.get("cliff_xcheck")
        if cx:
            agree = []
            if "cut_agrees" in cx:
                agree.append("cut %s" % ("agrees" if cx["cut_agrees"]
                                         else "DISAGREES"))
            if "add_agrees" in cx:
                agree.append("add %s" % ("agrees" if cx["add_agrees"]
                                         else "DISAGREES"))
            a("  cliff xcheck vs compiler: %s (report reduction=%s add=%s)"
              % (", ".join(agree) or "n/a",
                 cx.get("report_reduction_to_better"),
                 (cx.get("report_next_worse") or {}).get("additional_units")))
        nx = ce.get("notes_xcheck") or {}
        if nx:
            bad = [k for k, v in nx.items()
                   if isinstance(v, tuple) and not v[2]]
            a("  readelf xcheck: %s%s" % (
                ", ".join("%s=%s" % (k, v[0]) for k, v in nx.items()
                          if isinstance(v, tuple)),
                " | MISMATCH: " + ",".join(bad) if bad else " | all agree"))
        a("econ: instrs=%s code=%s | global ld/st=%s/%s (%s/%s) | "
          "valu=%s scalar=%s matrix=%s wmma=%s swmmac=%s | hazards=%s "
          "spills=%s (plan %s, mat %s, reload %s)" % (
              eco["instruction_count"], _fmt_bytes(eco["code_byte_count"]),
              eco["global_load_count"], eco["global_store_count"],
              _fmt_bytes(eco["global_load_byte_count"]),
              _fmt_bytes(eco["global_store_byte_count"]),
              eco["vector_alu_count"], eco["scalar_alu_count"],
              eco["matrix_count"], eco["wmma_count"], eco["swmmac_count"],
              eco["schedule_hazard_gap_count"], eco["allocation_spill_count"],
              eco["allocation_spill_plan_count"],
              _fmt_bytes(eco["materialized_spill_bytes"]),
              _fmt_bytes(eco["materialized_reload_bytes"])))
        wp = eco.get("wait_plan") or {}
        if wp:
            a("waits: actions=%s full_drain=%s partial=%s max_outstanding=%s"
              % (wp.get("action_count"), wp.get("full_drain_count"),
                 wp.get("partial_wait_count"),
                 wp.get("max_outstanding_before")))
        isa = ce.get("isa")
        if isa:
            a("isa: instrs=%d code=%s | v_cndmask=%d s_waitcnt=%d "
              "(vmcnt=%s lgkmcnt=%s) s_delay_alu=%d s_barrier=%d "
              "s_cbranch=%d" % (
                  isa["instruction_count"], _fmt_bytes(isa["code_bytes"]),
                  isa["v_cndmask"], isa["s_waitcnt"],
                  isa.get("wait_vmcnt", 0), isa.get("wait_lgkmcnt", 0),
                  isa["s_delay_alu"], isa["s_barrier"], isa["s_cbranch"]))
            widths = []
            for k in sorted(isa):
                if k.startswith("load_w") and k != "load_w_unknown":
                    widths.append("%s=%d" % (k[5:], isa[k]))
            a("isa: vmem ld/st=%d/%d (%s B/%s B) widths{%s} | lds r/w=%d/%d "
              "| smem=%d | valu=%d (fma=%d wmma=%d mfma=%d) valu:vmem=%s" % (
                  isa["vmem_load"], isa["vmem_store"],
                  isa["vmem_load_bytes"], isa["vmem_store_bytes"],
                  ",".join(widths) or "-",
                  isa["lds_read"], isa["lds_write"], isa["smem"],
                  isa["valu"], isa["v_fma"], isa["v_wmma"], isa["v_mfma"],
                  isa["valu_per_vmem"]))
            xc = ce.get("isa_code_bytes_xcheck")
            if xc:
                a("isa xcheck: objdump code bytes %d vs report %d -> %s" % (
                    xc[0], xc[1], "agree" if xc[2] else "MISMATCH"))
        waste = ce.get("waste")
        if waste:
            a("waste: waits/vmem-load=%s s_delay_alu/100valu=%s "
              "pred+branch-share=%s narrow-load=%s (%d/%d loads <b128)" % (
                  waste.get("waits_per_vmem_load"),
                  waste.get("delay_alu_per_100_valu"),
                  waste.get("predication_branch_share"),
                  waste.get("narrow_load_ratio"),
                  (waste.get("total_vector_loads") or 0)
                  - (waste.get("wide_loads_b128_plus") or 0),
                  waste.get("total_vector_loads") or 0))
            for fl in waste.get("flags") or []:
                a("  LEAK FLAG: %s" % fl)
        hs = ce.get("hotspot")
        if hs:
            a("vgpr hotspot: peak %s units (%s values) at block %s point %s "
              "op %s" % (hs.get("peak_live_units"), hs.get("peak_live_values"),
                         hs.get("peak_block"), hs.get("peak_point"),
                         hs.get("peak_operation")))
            for o in hs.get("top_origins") or []:
                a("  origin: %s tag=%s sample=%r live=%s units" % (
                    o.get("origin_operation"), o.get("semantic_tag"),
                    o.get("sample_value"), o.get("live_units")))
            bd = hs.get("band")
            if bd:
                a("  in schedule band: block %s idx=%s first_packet=%s "
                  "bands=%s origin=%s tag=%s sample=%r" % (
                      bd.get("block"), bd.get("block_index"),
                      bd.get("first_packet_index"), bd.get("band_count"),
                      bd.get("origin_operation"), bd.get("semantic_tag"),
                      bd.get("sample_value")))
        a("")
    e0 = (card.get("entries") or [{}])[0].get("economics") or {}
    if e0:
        a("module source-low memory: source=%s issued_r/w=%s/%s "
          "dynamic_issued_r/w=%s/%s packets=%s" % (
              _fmt_bytes(e0.get("module_source_byte_count")),
              _fmt_bytes(e0.get("module_issued_read_byte_count")),
              _fmt_bytes(e0.get("module_issued_write_byte_count")),
              _fmt_bytes(e0.get("module_dynamic_issued_read_byte_count")),
              _fmt_bytes(e0.get("module_dynamic_issued_write_byte_count")),
              e0.get("module_packet_count")))
        a("schedule band summary rows: %s" % card.get(
            "schedule_band_summary_row_count"))
    ba = card.get("byte_amp")
    if ba and ba.get("ratio") is not None:
        line = ("byte amplification: %.2fx unique (%d B low-dynamic issued "
                "vs %d B unique, basis: %s)"
                % (ba["ratio"], ba.get("low_dynamic_issued_bytes") or 0,
                   ba.get("source_unique_bytes") or 0,
                   ba.get("source_unique_basis")))
        if ba.get("caveat"):
            line += " [%s]" % ba["caveat"]
        a(line)
        flag = ba.get("flag_text")
        if not flag and ba["ratio"] > getattr(args, "byte_amp_flag",
                                              BYTE_AMP_FLAG_DEFAULT):
            flag = ("RE-FETCH / COALESCING LEAK (%.2fx unique bytes) - NOT "
                    "at memory floor!" % ba["ratio"])
        if flag:
            a("  LEAK FLAG: %s" % flag)
    return "\n".join(L)


def _render_npu(card, a):
    npu = card.get("npu") or {}
    a("npu aie2p entries: %d" % len(npu.get("entries", [])))
    for e in npu.get("entries", []):
        a("  %-34s instrs=%-6s coissued=%-6s vliw=%-6s code=%-9s "
          "spills=%s mat=%s hazards=%s matrix=%s vec=%s scalar=%s" % (
              e["function"], e["instruction_count"],
              e["coissued_instruction_count"], e["vliw_pack_ratio"],
              _fmt_bytes(e["code_byte_count"]), e["allocation_spill_count"],
              _fmt_bytes(e["materialized_spill_bytes"]),
              e["schedule_hazard_gap_count"], e["matrix_count"],
              e["vector_alu_count"], e["scalar_alu_count"]))
    for pp in npu.get("pipeline_plans", []):
        a("pipeline plan root=%s realization=%s programs=%s" % (
            pp["root"], pp["realization"], pp["program_count"]))
        a("  worker code=%s headroom=%s | tile local max=%s headroom=%s" % (
            _fmt_bytes(pp["worker_code_byte_count"]),
            _fmt_bytes(pp["minimum_worker_code_headroom_byte_count"]),
            _fmt_bytes(pp["maximum_tile_local_memory_byte_count"]),
            _fmt_bytes(pp["minimum_tile_local_memory_headroom_byte_count"])))
        for m in pp.get("memories", []):
            if not m["capacity_byte_count"]:
                continue
            flag = (" !! " + m["warning"]) if m["warning"] else ""
            a("  mem[%s] @%s cap=%s banks=%sx16KiB max_bank=%s occupied=%s%s"
              % (m["memory_index"], m["placement"],
                 _fmt_bytes(m["capacity_byte_count"]), m["banks_16kib"],
                 _fmt_bytes(m["maximum_bank_storage_byte_count"]),
                 _fmt_bytes(m["occupied_byte_count"]), flag))


def render_roofline(rows, ceiling_gbps, target_gbps, span):
    L = []
    a = L.append
    a("=== roofline pareto (ceiling %.1f GB/s, target %.1f GB/s) ===" % (
        ceiling_gbps, target_gbps))
    if span:
        a("profile span: %.3f ms/tok | sum(dispatches) %.3f | gaps %.3f" % (
            span["span_ms_tok"], span["sum_ms_tok"], span["gaps_ms_tok"]))
    a("%-36s %10s %12s %10s %8s %12s" % (
        "kernel", "ms/tok", "bytes/tok", "GB/s", "%ceil", "recover ms/tok"))
    for r in rows:
        if r["achieved_gbps"] is None:
            a("%-36s %10.3f %12s %10s %8s %12s" % (
                r["kernel"], r["ms_tok"],
                _fmt_bytes(r["bytes_per_tok"]) if r["bytes_per_tok"] else "n/a",
                "n/a", "n/a", "no-bytes"))
        else:
            a("%-36s %10.3f %12s %10.2f %7.1f%% %12.4f" % (
                r["kernel"], r["ms_tok"], _fmt_bytes(r["bytes_per_tok"]),
                r["achieved_gbps"], r["pct_ceiling"],
                r["recoverable_ms_tok"]))
    return "\n".join(L)


# ---------------------------------------------------------------------------
# diff
# ---------------------------------------------------------------------------

def _cliff_summary(occ):
    res = []
    for r in occ.get("resources", []):
        if r["kind"] == "fixed_limit":
            continue
        res.append({
            "name": r["name"], "units": r["units"], "tier": r["tier_calc"],
            "cut": r["cut"], "add": r["add"], "capped": r["capped"],
        })
    return {"limiting": occ.get("limiting_resource"),
            "waves": occ.get("resident_subgroups_per_simd"),
            "resources": res}


def diff_cards(base, cand):
    """Concise candidate-vs-baseline delta across two built cards."""
    out = {"entries": [], "module": {}}
    b_entries = {e["occupancy"]["function"]: e for e in base.get("entries", [])}
    c_entries = {e["occupancy"]["function"]: e for e in cand.get("entries", [])}
    for fname in sorted(set(b_entries) | set(c_entries)):
        b = b_entries.get(fname)
        c = c_entries.get(fname)
        if b is None or c is None:
            out["entries"].append({"function": fname,
                                   "status": "added" if c else "removed"})
            continue
        bo, co = b["occupancy"], c["occupancy"]
        be, ce = b["economics"], c["economics"]
        d = {"function": fname}
        for key, label in (("vgpr_final", "vgpr"), ("sgpr_final", "sgpr"),
                           ("lds_bytes", "lds"), ("private_bytes", "private"),
                           ("resident_subgroups_per_simd", "waves_per_simd"),
                           ("occupancy_percent", "occ_pct")):
            bv, cv = bo.get(key), co.get(key)
            if bv != cv:
                d[label] = {"base": bv, "cand": cv,
                            "delta": (cv - bv) if (bv is not None and
                                                   cv is not None) else None}
        if bo.get("limiting_resource") != co.get("limiting_resource"):
            d["limiting_resource"] = {"base": bo.get("limiting_resource"),
                                      "cand": co.get("limiting_resource")}
        for key, label in (("allocation_spill_count", "spills"),
                           ("materialized_spill_bytes", "spill_bytes"),
                           ("schedule_hazard_gap_count", "hazards"),
                           ("instruction_count", "instrs"),
                           ("code_byte_count", "code_bytes"),
                           ("global_load_count", "global_loads"),
                           ("global_store_count", "global_stores"),
                           ("vector_alu_count", "valu"),
                           ("matrix_count", "matrix")):
            bv, cv = be.get(key), ce.get(key)
            if bv != cv:
                d[label] = {"base": bv, "cand": cv,
                            "delta": (cv - bv) if (bv is not None and
                                                   cv is not None) else None}
        bi, ci = b.get("isa"), c.get("isa")
        if bi and ci:
            isa_d = {}
            for key in ("v_cndmask", "s_waitcnt", "s_delay_alu", "s_barrier",
                        "vmem_load", "vmem_store", "lds_read", "lds_write",
                        "valu", "v_fma", "instruction_count", "code_bytes"):
                if bi.get(key) != ci.get(key):
                    isa_d[key] = {"base": bi.get(key), "cand": ci.get(key),
                                  "delta": ci.get(key) - bi.get(key)}
            if isa_d:
                d["isa"] = isa_d
        def _cats(flags):
            return {f.split(" (")[0] for f in flags}
        bw = _cats((b.get("waste") or {}).get("flags") or [])
        cw = _cats((c.get("waste") or {}).get("flags") or [])
        if bw != cw:
            d["leak_flags"] = {
                "base": sorted((b.get("waste") or {}).get("flags") or []),
                "cand": sorted((c.get("waste") or {}).get("flags") or []),
                "added": sorted(cw - bw), "removed": sorted(bw - cw)}
        d["cliff"] = {"base": _cliff_summary(bo), "cand": _cliff_summary(co)}
        out["entries"].append(d)
    b0 = (base.get("entries") or [{}])[0].get("economics") or {}
    c0 = (cand.get("entries") or [{}])[0].get("economics") or {}
    for key in ("module_source_byte_count", "module_issued_read_byte_count",
                "module_issued_write_byte_count",
                "module_dynamic_issued_read_byte_count",
                "module_dynamic_issued_write_byte_count"):
        bv, cv = b0.get(key), c0.get(key)
        if bv != cv:
            out["module"][key] = {
                "base": bv, "cand": cv,
                "delta": (cv - bv) if (bv is not None and cv is not None)
                else None}
    bba = (base.get("byte_amp") or {}).get("ratio")
    cba = (cand.get("byte_amp") or {}).get("ratio")
    if bba != cba:
        out["module"]["byte_amp_ratio"] = {
            "base": bba, "cand": cba,
            "delta": (cba - bba) if (bba is not None and cba is not None)
            else None}
    return out


def render_diff_text(diff, base_name, cand_name):
    L = []
    a = L.append
    a("=== diff: %s -> %s ===" % (base_name, cand_name))
    for e in diff["entries"]:
        if "status" in e:
            a("entry %s: %s" % (e["function"], e["status"]))
            continue
        parts = []
        for k, v in e.items():
            if k in ("function", "cliff", "isa"):
                continue
            if isinstance(v, dict) and "delta" in v:
                parts.append("%s %s->%s (%+s)" % (k, v["base"], v["cand"],
                                                  v["delta"]))
        a("entry %s: %s" % (e["function"], "; ".join(parts) or "unchanged"))
        if "isa" in e:
            ip = ["%s %s->%s (%+d)" % (k, v["base"], v["cand"], v["delta"])
                  for k, v in e["isa"].items()]
            a("  isa: " + "; ".join(ip))
        if "leak_flags" in e:
            lf = e["leak_flags"]
            a("  leak flags: added=%s removed=%s"
              % (lf["added"] or "-", lf["removed"] or "-"))
        cb, cc = e["cliff"]["base"], e["cliff"]["cand"]
        if cb != cc:
            for tag, cs in (("base", cb), ("cand", cc)):
                a("  cliff %s: limiting=%s waves=%s" % (tag, cs["limiting"],
                                                        cs["waves"]))
                for r in cs["resources"]:
                    a("    %s units=%s tier=%s cut=%s add=%s%s" % (
                        r["name"], r["units"], r["tier"],
                        r["cut"]["units"] if r["cut"] else "-",
                        r["add"]["units"] if r["add"] else "-",
                        " capped" if r["capped"] else ""))
    for k, v in diff["module"].items():
        d = v.get("delta")
        a("module %s: %s -> %s (%s)" % (
            k, v["base"], v["cand"],
            ("%+g" % d) if isinstance(d, (int, float)) else "n/a"))
    return "\n".join(L)


# ---------------------------------------------------------------------------
# suggest (optional subprocess; cleanly surfaced)
# ---------------------------------------------------------------------------

def run_suggest(report_path, loom_bin, max_findings=5):
    tool = os.path.join(loom_bin, "loom-compile-report")
    if not os.path.exists(tool):
        return None
    rc, so, se = run_cmd([tool, "suggest", report_path], timeout=120)
    if rc != 0:
        return {"rc": rc, "error": se.strip()[:400]}
    lines = so.splitlines()
    head = []
    findings = []
    cur = None
    for line in lines:
        if re.match(r"^\[\w", line):
            if cur:
                findings.append(cur)
            cur = [line]
        elif cur is not None:
            cur.append(line)
        else:
            head.append(line)
    if cur:
        findings.append(cur)
    out = head + [""] + ["\n".join(f) for f in findings[:max_findings]]
    if len(findings) > max_findings:
        out.append("... %d more findings (run loom-compile-report suggest "
                   "directly for all)" % (len(findings) - max_findings))
    return {"rc": 0, "text": "\n".join(out), "finding_count": len(findings)}


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(
        description="one-screen loom kernel bottleneck card (cpu-only)")
    p.add_argument("inputs", nargs="*",
                   help=".loom / .json / .hsaco / .txt inputs")
    p.add_argument("--target", default=GPU_TARGET_DEFAULT)
    p.add_argument("--mcpu", default="gfx1151")
    p.add_argument("--loom-bin", default=LOOM_BIN_DEFAULT)
    p.add_argument("--readelf", default=READELF_DEFAULT)
    p.add_argument("--objdump", default=OBJDUMP_DEFAULT)
    p.add_argument("--json", action="store_true", help="emit card as JSON")
    p.add_argument("--diff", nargs=2, metavar=("BASE", "CAND"),
                   help="diff two inputs (any supported extension)")
    p.add_argument("--profile-log", help="NC16_HAL_PROFILE=1 log for roofline")
    p.add_argument("--bytes-json", help="optional physical bytes/tok map")
    p.add_argument("--ceiling-gbps", type=float, default=None,
                   help="roofline reference GB/s (default: family dram floor)")
    p.add_argument("--target-gbps", type=float, default=None,
                   help="recoverable-ms reference GB/s (default: 240 gfx, "
                        "floor npu)")
    p.add_argument("--suggest", action="store_true",
                   help="append loom-compile-report suggest findings")
    p.add_argument("--no-isa", dest="isa", action="store_false",
                   help="skip objdump disassembly anatomy")
    p.add_argument("--sanitizer", default=None,
                   help="pass --sanitizer=... to loom-compile")
    p.add_argument("--ir-gate", action="store_true",
                   help="also dump pre-scf IR (for scf.while gates)")
    p.add_argument("--notes-text", help="precomputed readelf --notes text")
    p.add_argument("--include-key", action="append", default=None,
                   help="force-include a large report span key (repeatable)")
    p.add_argument("--keep-temps", action="store_true")
    p.add_argument("--workdir", default=None,
                   help="dir for compile artifacts (default: tempdir)")
    p.add_argument("--grid", action="append", default=None,
                   help="grid dims: FUNC=GxGY, GxGY, FUNC=N or N (repeatable; "
                        "bare applies to all entries)")
    p.add_argument("--cus", type=int, default=None,
                   help="CU count for grid analysis (default 40 gfx1151)")
    p.add_argument("--simds-per-cu", type=int, default=None,
                   help="SIMDs per CU (default 4)")
    p.add_argument("--dram-floor-gbps", type=float, default=None,
                   help="DRAM floor GB/s for gate (a) (default 250.0 gfx / "
                        "80.0 npu rw, 60.0 npu read)")
    p.add_argument("--npu-rw-mode", choices=("read", "rw"), default="rw",
                   help="npu DRAM floor mode: read-only 60.0 GB/s or "
                        "combined read+write 80.0 GB/s (default rw)")
    p.add_argument("--compute-tflops", type=float, default=None,
                   help="compute peak TFLOPS for the compute-bound gate "
                        "(default: none for gfx, XDNA2 dense for npu)")
    p.add_argument("--flops-per-tok", default=None,
                   help="flops/tok: a float (all kernels) or a json map path "
                        "{kernel: flops}")
    p.add_argument("--min-grid-util", type=float,
                   default=CEILING_GRID_UTIL_MIN_DEFAULT,
                   help="gate (c): minimum grid utilization (default 0.90)")
    p.add_argument("--max-byte-amp", type=float,
                   default=CEILING_BYTE_AMP_MAX_DEFAULT,
                   help="gate (b): maximum byte amplification (default 1.10)")
    p.add_argument("--byte-amp-flag", type=float, default=BYTE_AMP_FLAG_DEFAULT,
                   help="advisory RE-FETCH leak flag threshold (default 1.15)")
    p.add_argument("--narrow-load-flag", type=float,
                   default=NARROW_LOAD_FLAG_DEFAULT,
                   help="UNVECTORIZED LOADS flag threshold (default 0.50)")
    p.add_argument("--ceiling-dram-pct", type=float,
                   default=CEILING_DRAM_PCT_DEFAULT,
                   help="gate (a) gpu: required %% of DRAM floor (default 94 "
                        "-> 235.0 GB/s of 250.0)")
    p.add_argument("--ceiling-npu-dram-pct", type=float,
                   default=CEILING_NPU_DRAM_PCT_DEFAULT,
                   help="gate (a) npu: required %% of DRAM floor (default 90 "
                        "-> 72.0 GB/s of 80.0 rw)")
    p.add_argument("--ceiling-compute-pct", type=float,
                   default=CEILING_COMPUTE_PCT_DEFAULT,
                   help="gate (a): required %% of compute peak (default 85)")
    p.add_argument("--agent-block", action="store_true",
                   help="print only the compact ~25-line agent prompt block")
    args = p.parse_args(argv)

    import shutil
    temps = []
    try:
        if args.diff:
            if args.workdir:
                bd = os.path.join(args.workdir, "base")
                cd = os.path.join(args.workdir, "cand")
            else:
                bd = tempfile.mkdtemp(prefix="loomcard_base_")
                cd = tempfile.mkdtemp(prefix="loomcard_cand_")
            base = load_side(args.diff[0], args, bd)
            cand = load_side(args.diff[1], args, cd)
            temps += [base.get("_workdir"), cand.get("_workdir")]
            bc = build_card(base, args)
            cc = build_card(cand, args)
            d = diff_cards(bc, cc)
            if args.json:
                print(json.dumps({"base": bc, "cand": cc, "diff": d},
                                 indent=1, default=str))
            else:
                print(render_diff_text(d, args.diff[0], args.diff[1]))
            tool = os.path.join(args.loom_bin, "loom-compile-report")
            rp = []
            for side in (base, cand):
                comp = side.get("compile")
                if comp and os.path.exists(comp["report"]):
                    rp.append(comp["report"])
                elif side["path"].endswith(".json"):
                    rp.append(side["path"])
            if len(rp) == 2 and os.path.exists(tool) and not args.json:
                rc, so, se = run_cmd([tool, "diff", rp[0], rp[1]], timeout=120)
                print("")
                print("=== loom-compile-report diff ===")
                print(so.strip() or se.strip())
            return 0

        if not args.inputs:
            p.error("no inputs (or use --diff BASE CAND)")

        wd = args.workdir or tempfile.mkdtemp(prefix="loomcard_")
        side = load_side(args.inputs[0], args, wd)
        temps.append(side.get("_workdir"))
        card = build_card(side, args)

        ceil0 = silicon_ceilings(args)
        ceiling_gbps = (args.ceiling_gbps
                        or ceil0.get("dram_floor_gbps")
                        or CEILING_GBPS_DEFAULT)
        target_gbps = (args.target_gbps
                       or (ceiling_gbps if ceil0.get("family") == "xdna2"
                           else TARGET_GBPS_DEFAULT))
        roof_rows = None
        prof = None
        if args.profile_log:
            with open(args.profile_log) as f:
                prof = parse_hal_profile(f.read())
            bytes_map = (load_bytes_json(args.bytes_json)
                         if args.bytes_json else {})
            roof_rows = roofline_join(prof, bytes_map, ceiling_gbps,
                                      target_gbps)
            card["roofline"] = {
                "ceiling_gbps": ceiling_gbps,
                "target_gbps": target_gbps,
                "span": prof.get("span"),
                "header": prof.get("header"),
                "rows": roof_rows,
            }
        ctx = analyze_gaps(card, args, profile=prof, roof_rows=roof_rows)
        card["gap_analysis"] = ctx

        suggest = None
        if args.suggest:
            comp = side.get("compile")
            rp = (comp["report"] if comp and os.path.exists(comp["report"])
                  else (side["path"] if side["path"].endswith(".json")
                        else None))
            if rp:
                suggest = run_suggest(rp, args.loom_bin)
                card["suggest"] = suggest

        if args.json:
            print(json.dumps(card, indent=1, default=str))
        elif args.agent_block:
            print(render_agent_block(card, ctx))
        else:
            print(render_text(card, args))
            if roof_rows is not None:
                print("")
                print(render_roofline(roof_rows, ceiling_gbps,
                                      target_gbps,
                                      card["roofline"]["span"]))
            print("")
            print(render_verdict_text(card, ctx))
            if suggest and suggest.get("text"):
                print("")
                print("=== loom-compile-report suggest (top findings) ===")
                print(suggest["text"])
        return 0
    finally:
        for t in temps:
            if t and not args.keep_temps and os.path.isdir(t):
                shutil.rmtree(t, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
