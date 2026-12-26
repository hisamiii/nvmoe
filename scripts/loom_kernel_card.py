#!/usr/bin/env python3
"""loom_kernel_card.py — one-screen bottleneck card for loom .loom kernels.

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
CEILING_GBPS_DEFAULT = 240.5   # flowz13 measured LPDDR5X ceiling
TARGET_GBPS_DEFAULT = 220.0    # recoverable-ms/tok reference rate
BIG_SPAN_SKIP_MB = 16.0        # auto-skip top-level report spans larger than this
LDS_DOMAIN_SIMDS = 4           # gfx1151 occupancy domain = 4 SIMDs (validated
                               # against 11 report cliff data points, see
                               # resource_tier(); cross-checked per entry)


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
        return card

    card_entries = []
    for e in entries:
        fname = e.get("function")
        ce = {
            "occupancy": entry_occupancy(e, constraints),
            "economics": entry_economics(e, report),
            "notes": notes.get(fname),
            "isa": isa.get(fname),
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
        a("module %s: %s -> %s (%+s)" % (k, v["base"], v["cand"], v["delta"]))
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
    p.add_argument("--ceiling-gbps", type=float, default=CEILING_GBPS_DEFAULT)
    p.add_argument("--target-gbps", type=float, default=TARGET_GBPS_DEFAULT)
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

        roof_rows = None
        if args.profile_log:
            with open(args.profile_log) as f:
                prof = parse_hal_profile(f.read())
            bytes_map = (load_bytes_json(args.bytes_json)
                         if args.bytes_json else {})
            roof_rows = roofline_join(prof, bytes_map, args.ceiling_gbps,
                                      args.target_gbps)
            card["roofline"] = {
                "ceiling_gbps": args.ceiling_gbps,
                "target_gbps": args.target_gbps,
                "span": prof.get("span"),
                "header": prof.get("header"),
                "rows": roof_rows,
            }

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
        else:
            print(render_text(card, args))
            if roof_rows is not None:
                print("")
                print(render_roofline(roof_rows, args.ceiling_gbps,
                                      args.target_gbps,
                                      card["roofline"]["span"]))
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
