#!/usr/bin/env python3
"""loom_probe.py - gfx1151 .loom source-region clock-probe injector & parser.

Injects zero-VGPR-perturbation hardware clock probes into GPU .loom kernels
using native RDNA3.5 SGPR instructions:
  - realtime: s_sendmsg_rtn_b32 {message = 131} (MSG_RTN_GET_REALTIME, 100 MHz)
  - cycles:   s_getreg_b32 {hwreg = 38941}      (HW_REG_SHADER_CYCLES [19:0])
  - both:     captures realtime ticks + 20-bit shader cycles per region

Probes accumulate per-region (total_ticks, sample_count, aux_ticks, reserved)
into a tiny host-visible scratch buffer (`view<1024xi64>`, 8 KiB) under a
`tid == 0` guard via `view.atomic.reduce<addi>`. All injected lines are bracketed
with `// >>> LOOM_PROF_BEGIN` .. `// <<< LOOM_PROF_END` markers so `strip_probes`
recovers the exact production .loom source with 0% prod overhead and
`prod_san_syms=0`.

CPU-only by construction: every subprocess scrubs GPU/NPU env vars and never
opens /dev/kfd or /dev/accel/accel0.
"""

from __future__ import annotations

import json
import os
import re
import struct
import subprocess
import tempfile
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Sequence, Tuple

LOOM_BIN_DEFAULT = "/home/q/Development/Scratch/loom-0.3/venv/bin"
READELF_DEFAULT = "/usr/lib/llvm/23/bin/llvm-readelf"
OBJDUMP_DEFAULT = "/usr/lib/llvm/23/bin/llvm-objdump"
GPU_TARGET_DEFAULT = "amdgpu:gfx1151"

PROBE_MAGIC = 0x4C4F4F4D50524F46  # "LOOMPROF"
PROBE_VERSION = 1
PROBE_HEADER_U64S = 8
PROBE_SLOT_U64S = 4
PROBE_BUF_U64S = 1024  # 8192 bytes -> up to 254 regions

CLOCK_MODE_IDS = {"realtime": 0, "cycles": 1, "both": 2}
CLOCK_MODE_NAMES = {v: k for k, v in CLOCK_MODE_IDS.items()}

MARKER_BEGIN = "// >>> LOOM_PROF_BEGIN"
MARKER_END = "// <<< LOOM_PROF_END"

# Matches explicit user region annotations:
#   // @loom_prof:region <name>  ...  // @loom_prof:end
#   // @prof:begin <name>        ...  // @prof:end
_EXPLICIT_BEGIN_RE = re.compile(
    r"^(\s*)//\s*@(?:loom_prof:region|prof:begin)\s+([A-Za-z0-9_.\-:]+)\s*$"
)
_EXPLICIT_END_RE = re.compile(
    r"^(\s*)//\s*@(?:loom_prof:end|prof:end)(?:\s+([A-Za-z0-9_.\-:]+))?\s*$"
)

# Matches kernel.def header and launch(...) parameter list
_KERNEL_DEF_RE = re.compile(
    r"^\s*kernel\.def\b.*?\btarget\((@[A-Za-z0-9_.\-]+)\).*?"
    r"(?:export\(\"([^\"]+)\"\)\s*)?@([A-Za-z0-9_.\-]+)\s*\("
)
_TARGET_DEF_RE = re.compile(
    r"^(\s*amdgpu\.target<)([^>]+)(>\s+@[A-Za-z0-9_.\-]+.*)$"
)
_SCF_FOR_RE = re.compile(
    r"^(\s*)(?:(?:%[A-Za-z0-9_]+(?:\s*,\s*%[A-Za-z0-9_]+)*\s*=\s*)?)"
    r"scf\.for\s+(%[A-Za-z0-9_]+)\s*="
)

_FORBIDDEN_PROD_SYM_RE = re.compile(
    r"(?:iree_asan_config|iree_tsan_config|__asan_|__tsan_|__ubsan_|"
    r"__loom_prof_|loom_sanitizer)",
    re.IGNORECASE,
)


@dataclass
class ProbeRegion:
    region_id: int
    kernel: str
    name: str
    file: str
    start_line: int
    end_line: int
    kind: str  # "explicit" | "scf.for" | "kernel"
    clock_mode: str
    slot_u64_offset: int  # offset in u64 elements from buffer start


def scrub_env(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    env = dict(os.environ)
    env["HIP_VISIBLE_DEVICES"] = ""
    env["ROCR_VISIBLE_DEVICES"] = ""
    env["CUDA_VISIBLE_DEVICES"] = ""
    if extra:
        env.update(extra)
    return env


def _run_cmd(argv: Sequence[str], timeout: int = 180) -> Tuple[int, str, str]:
    try:
        p = subprocess.run(
            list(argv),
            capture_output=True,
            text=True,
            timeout=timeout,
            env=scrub_env(),
        )
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as exc:
        return 124, exc.stdout or "", (exc.stderr or "") + "\ntimeout"
    except FileNotFoundError as exc:
        return 127, "", str(exc)


def _strip_line_comment(line: str) -> str:
    idx = line.find("//")
    return line if idx < 0 else line[:idx]


def _brace_delta(line: str) -> int:
    code = _strip_line_comment(line)
    in_str = False
    esc = False
    delta = 0
    for ch in code:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            delta += 1
        elif ch == "}":
            delta -= 1
    return delta


def _find_matching_brace(lines: Sequence[str], start_idx: int, start_col: int = 0) -> int:
    """Return line index where the first '{' at or after (start_idx, start_col) closes."""
    depth = 0
    opened = False
    for i in range(start_idx, len(lines)):
        code = _strip_line_comment(lines[i])
        if i == start_idx and start_col > 0:
            code = code[start_col:]
        for ch in code:
            if ch == "{":
                depth += 1
                opened = True
            elif ch == "}":
                if not opened:
                    continue
                depth -= 1
                if depth == 0:
                    return i
    return -1


def _find_launch_span(lines: Sequence[str], kdef_idx: int) -> Optional[Tuple[int, int, int, int]]:
    """Find (launch_kw_line, launch_close_paren_line, body_open_line, body_close_line)."""
    # First block is launch.config { ... }, followed by `} launch(...) { ... }`
    cfg_close = _find_matching_brace(lines, kdef_idx)
    if cfg_close < 0:
        return None
    launch_line = -1
    for i in range(cfg_close, min(cfg_close + 6, len(lines))):
        if re.search(r"\blaunch\s*\(", _strip_line_comment(lines[i])):
            launch_line = i
            break
    if launch_line < 0:
        return None
    # Track parens from `launch(` to find the closing `)` and body `{`
    paren_depth = 0
    in_launch = False
    close_paren_line = -1
    body_open_line = -1
    body_open_col = 0
    for i in range(launch_line, len(lines)):
        code = _strip_line_comment(lines[i])
        pos = 0
        if i == launch_line:
            m = re.search(r"\blaunch\s*\(", code)
            pos = m.end() - 1 if m else 0
        for col in range(pos, len(code)):
            ch = code[col]
            if ch == "(":
                paren_depth += 1
                in_launch = True
            elif ch == ")":
                paren_depth -= 1
                if in_launch and paren_depth == 0:
                    close_paren_line = i
            elif ch == "{" and close_paren_line >= 0:
                body_open_line = i
                body_open_col = col
                break
        if body_open_line >= 0:
            break
    if close_paren_line < 0 or body_open_line < 0:
        return None
    body_close_line = _find_matching_brace(lines, body_open_line, body_open_col)
    if body_close_line < 0:
        return None
    return launch_line, close_paren_line, body_open_line, body_close_line


def _helper_block(clock_mode: str) -> List[str]:
    out = [MARKER_BEGIN + " helpers"]
    if clock_mode in ("realtime", "both"):
        out.extend([
            "low.func.def inline target<amdgpu.gfx11.generic.core> @__loom_prof_realtime32() -> (reg<amdgpu.sgpr>) asm {",
            "  s_waitcnt {vmcnt = 0}",
            "  s_waitcnt_vscnt {vscnt = 0}",
            "  %t = s_sendmsg_rtn_b32 {message = 131}",
            "  s_waitcnt {lgkmcnt = 0}",
            "  return %t",
            "}",
        ])
    if clock_mode in ("cycles", "both"):
        # hwreg 38941 = 0x981D = hwreg(HW_REG_SHADER_CYCLES, 0, 20) on gfx1151
        out.extend([
            "low.func.def inline target<amdgpu.gfx11.generic.core> @__loom_prof_cycles32() -> (reg<amdgpu.sgpr>) asm {",
            "  s_waitcnt {vmcnt = 0}",
            "  s_waitcnt_vscnt {vscnt = 0}",
            "  %c = s_getreg_b32 {hwreg = 38941}",
            "  return %c",
            "}",
        ])
    out.append(MARKER_END + " helpers")
    return out


def _prologue_lines(indent: str, clock_mode: str) -> List[str]:
    out = [
        f"{indent}{MARKER_BEGIN} prologue",
        f"{indent}%__lp_o0 = index.constant 0 : offset",
        f"{indent}%__lp_c0 = index.constant 0 : index",
        f"{indent}%__lp_tid = kernel.workitem.id<x> : index",
        f"{indent}%__lp_is0 = index.cmp eq, %__lp_tid, %__lp_c0 : index",
        f"{indent}%__lp_one64 = scalar.constant 1 : i64",
        f"{indent}%__lp_v = buffer.view %__loom_prof_buf[%__lp_o0] : buffer -> view<{PROBE_BUF_U64S}xi64>",
    ]
    if clock_mode in ("cycles", "both"):
        out.append(f"{indent}%__lp_mask20 = scalar.constant 1048575 : i32")
    out.append(f"{indent}{MARKER_END} prologue")
    return out


def _region_start_lines(indent: str, rid: int, clock_mode: str) -> List[str]:
    out = [f"{indent}{MARKER_BEGIN} region:{rid}:start"]
    if clock_mode in ("realtime", "both"):
        out.append(f"{indent}%__lp_rt0_{rid} = low.invoke @__loom_prof_realtime32() : () -> (i32)")
    if clock_mode in ("cycles", "both"):
        out.append(f"{indent}%__lp_cy0_{rid} = low.invoke @__loom_prof_cycles32() : () -> (i32)")
    out.append(f"{indent}{MARKER_END} region:{rid}:start")
    return out


def _region_end_lines(indent: str, rid: int, slot_u64: int, clock_mode: str) -> List[str]:
    out = [f"{indent}{MARKER_BEGIN} region:{rid}:end"]
    if clock_mode in ("realtime", "both"):
        out.append(f"{indent}%__lp_rt1_{rid} = low.invoke @__loom_prof_realtime32() : () -> (i32)")
        out.append(f"{indent}%__lp_drt_{rid} = scalar.subi %__lp_rt1_{rid}, %__lp_rt0_{rid} : i32")
    if clock_mode in ("cycles", "both"):
        out.append(f"{indent}%__lp_cy1_{rid} = low.invoke @__loom_prof_cycles32() : () -> (i32)")
        out.append(f"{indent}%__lp_dcy_r_{rid} = scalar.subi %__lp_cy1_{rid}, %__lp_cy0_{rid} : i32")
        out.append(f"{indent}%__lp_dcy_{rid} = scalar.andi %__lp_dcy_r_{rid}, %__lp_mask20 : i32")

    out.append(f"{indent}scf.if %__lp_is0 {{")
    out.append(f"{indent}  %__lp_s0_{rid} = index.constant {slot_u64} : index")
    out.append(f"{indent}  %__lp_s1_{rid} = index.constant {slot_u64 + 1} : index")
    if clock_mode == "realtime":
        out.append(f"{indent}  %__lp_v0_{rid} = scalar.extui %__lp_drt_{rid} : i32 to i64")
        out.append(f"{indent}  view.atomic.reduce<addi> %__lp_v0_{rid}, %__lp_v[%__lp_s0_{rid}] {{ordering = relaxed, scope = device}} : i64, view<{PROBE_BUF_U64S}xi64>")
    elif clock_mode == "cycles":
        out.append(f"{indent}  %__lp_v0_{rid} = scalar.extui %__lp_dcy_{rid} : i32 to i64")
        out.append(f"{indent}  view.atomic.reduce<addi> %__lp_v0_{rid}, %__lp_v[%__lp_s0_{rid}] {{ordering = relaxed, scope = device}} : i64, view<{PROBE_BUF_U64S}xi64>")
    else:
        out.append(f"{indent}  %__lp_s2_{rid} = index.constant {slot_u64 + 2} : index")
        out.append(f"{indent}  %__lp_v0_{rid} = scalar.extui %__lp_drt_{rid} : i32 to i64")
        out.append(f"{indent}  %__lp_v2_{rid} = scalar.extui %__lp_dcy_{rid} : i32 to i64")
        out.append(f"{indent}  view.atomic.reduce<addi> %__lp_v0_{rid}, %__lp_v[%__lp_s0_{rid}] {{ordering = relaxed, scope = device}} : i64, view<{PROBE_BUF_U64S}xi64>")
        out.append(f"{indent}  view.atomic.reduce<addi> %__lp_v2_{rid}, %__lp_v[%__lp_s2_{rid}] {{ordering = relaxed, scope = device}} : i64, view<{PROBE_BUF_U64S}xi64>")
    out.append(f"{indent}  view.atomic.reduce<addi> %__lp_one64, %__lp_v[%__lp_s1_{rid}] {{ordering = relaxed, scope = device}} : i64, view<{PROBE_BUF_U64S}xi64>")
    out.append(f"{indent}}}")
    out.append(f"{indent}{MARKER_END} region:{rid}:end")
    return out


def inject_probes(
    source_text: str,
    source_file: str = "<memory>",
    clock_mode: str = "realtime",
    auto_loops: bool = True,
    kernel_filter: Optional[Sequence[str]] = None,
    max_loop_depth: int = 1,
) -> Tuple[str, Dict]:
    """Inject hardware clock probes into a GPU .loom source string.

    Returns (instrumented_source, probe_map_dict).
    """
    if clock_mode not in CLOCK_MODE_IDS:
        raise ValueError(f"unsupported clock_mode {clock_mode!r}; expected realtime|cycles|both")

    # Ensure idempotency: strip any prior probe injection before re-injecting.
    clean_text = strip_probes(source_text)
    lines = clean_text.splitlines()
    filter_set = set(kernel_filter) if kernel_filter else None

    # Locate all amdgpu.target declarations to know whether any target is generic
    target_arch: Dict[str, str] = {}
    first_target_line = -1
    for i, line in enumerate(lines):
        m = _TARGET_DEF_RE.match(line)
        if m:
            if first_target_line < 0:
                first_target_line = i
            arch = m.group(2).strip()
            sm = re.search(r"(@[A-Za-z0-9_.\-]+)", m.group(3))
            if sm:
                target_arch[sm.group(1)] = arch

    # Locate kernels and discover regions inside each kernel launch body
    kernels_info = []
    regions: List[ProbeRegion] = []
    next_rid = 0

    for i, line in enumerate(lines):
        km = _KERNEL_DEF_RE.match(line)
        if not km:
            continue
        target_sym, export_name, fn_name = km.group(1), km.group(2), km.group(3)
        kname = export_name or fn_name
        if filter_set is not None and kname not in filter_set and fn_name not in filter_set:
            continue
        span = _find_launch_span(lines, i)
        if span is None:
            continue
        launch_line, close_paren_line, body_open_line, body_close_line = span

        # Discover explicit regions first
        found_regions = []  # (start_idx, end_idx, name, kind, indent)
        stack = []
        for idx in range(body_open_line + 1, body_close_line):
            mb = _EXPLICIT_BEGIN_RE.match(lines[idx])
            if mb:
                stack.append((idx, mb.group(2), mb.group(1)))
                continue
            me = _EXPLICIT_END_RE.match(lines[idx])
            if me and stack:
                s_idx, rname, ind = stack.pop()
                found_regions.append((s_idx, idx, rname, "explicit", ind))

        # Auto-discover scf.for loops if requested and no explicit markers exist in this kernel
        if auto_loops and not found_regions:
            # Track scf.for nesting depth inside the launch body
            for_end_stack: List[int] = []
            for idx in range(body_open_line + 1, body_close_line):
                while for_end_stack and idx > for_end_stack[-1]:
                    for_end_stack.pop()
                fm = _SCF_FOR_RE.match(lines[idx])
                if fm:
                    end_idx = _find_matching_brace(lines, idx)
                    if end_idx > idx and end_idx < body_close_line:
                        depth = len(for_end_stack) + 1
                        for_end_stack.append(end_idx)
                        if depth <= max_loop_depth:
                            iv = fm.group(2).lstrip("%")
                            # If `scf.for` is the RHS of a multi-line `%a, %b,\n  %c = scf.for ...`
                            # assignment, hoist the region start above all LHS continuation lines.
                            s_idx = idx
                            lhs_prefix = lines[idx].split("scf.for")[0].strip()
                            if not lhs_prefix:
                                prev = idx - 1
                                while prev > body_open_line and (
                                    not lines[prev].strip()
                                    or lines[prev].lstrip().startswith("//")
                                ):
                                    prev -= 1
                                if prev > body_open_line and _strip_line_comment(lines[prev]).rstrip().endswith("="):
                                    s_idx = prev
                            while s_idx > body_open_line + 1:
                                p2 = s_idx - 1
                                if _strip_line_comment(lines[p2]).rstrip().endswith(","):
                                    s_idx = p2
                                else:
                                    break
                            ind = lines[s_idx][: len(lines[s_idx]) - len(lines[s_idx].lstrip())]
                            rname = f"L{s_idx + 1}-L{end_idx + 1}:scf.for({iv})"
                            found_regions.append((s_idx, end_idx, rname, "scf.for", ind))

        if not found_regions:
            continue

        # Sort by start_idx ascending
        found_regions.sort(key=lambda x: (x[0], -x[1]))

        # Assign region IDs
        k_regions = []
        for s_idx, e_idx, rname, rkind, ind in found_regions:
            slot_u64 = PROBE_HEADER_U64S + next_rid * PROBE_SLOT_U64S
            if slot_u64 + PROBE_SLOT_U64S > PROBE_BUF_U64S:
                break
            reg = ProbeRegion(
                region_id=next_rid,
                kernel=kname,
                name=rname,
                file=source_file,
                start_line=s_idx + 1,
                end_line=e_idx + 1,
                kind=rkind,
                clock_mode=clock_mode,
                slot_u64_offset=slot_u64,
            )
            regions.append(reg)
            k_regions.append((reg, s_idx, e_idx, ind))
            next_rid += 1

        if k_regions:
            kernels_info.append({
                "kernel": kname,
                "target_sym": target_sym,
                "kdef_line": i,
                "launch_line": launch_line,
                "close_paren_line": close_paren_line,
                "body_open_line": body_open_line,
                "body_close_line": body_close_line,
                "regions": k_regions,
            })

    if not kernels_info:
        return clean_text, {
            "schema": "loom.probe_map.v1",
            "source_file": source_file,
            "clock_mode": clock_mode,
            "clock_mode_id": CLOCK_MODE_IDS[clock_mode],
            "default_freq_hz": 100_000_000 if clock_mode != "cycles" else 2_700_000_000,
            "num_regions": 0,
            "regions": [],
        }

    # Build line-level edits:
    # - Before/after maps keyed by original 0-based line index
    insert_before: Dict[int, List[str]] = {}
    insert_after: Dict[int, List[str]] = {}
    line_overrides: Dict[int, str] = {}

    # Place helpers right before the first kernel.def (after amdgpu.target defs)
    helper_anchor = kernels_info[0]["kdef_line"]
    if first_target_line >= 0 and helper_anchor <= first_target_line:
        helper_anchor = first_target_line + 1
    insert_before.setdefault(helper_anchor, []).extend(
        _helper_block(clock_mode)
    )

    for ki in kernels_info:
        cp_idx = ki["close_paren_line"]
        bo_idx = ki["body_open_line"]
        bc_idx = ki["body_close_line"]

        # Append `%__loom_prof_buf: buffer` to launch(...) signature
        orig_cp = lines[cp_idx]
        # Find the last ')' before '{' (or end of line)
        brace_pos = orig_cp.find("{")
        search_end = brace_pos if brace_pos >= 0 else len(orig_cp)
        rparen = orig_cp.rfind(")", 0, search_end)
        if rparen >= 0:
            prefix = orig_cp[:rparen]
            # Check if launch() had zero params
            has_params = bool(re.search(r"%[A-Za-z0-9_]+", prefix)) or (cp_idx > ki["launch_line"])
            sep = ", " if has_params else ""
            line_overrides[cp_idx] = (
                prefix + f"{sep}%__loom_prof_buf: buffer" + orig_cp[rparen:]
            )

        # Find insertion point for prologue: right after any initial buffer.assume.noalias
        prologue_after = bo_idx
        scan_limit = min(bo_idx + 12, bc_idx)
        for j in range(bo_idx + 1, scan_limit):
            if "buffer.assume.noalias" in lines[j]:
                # Advance past continuation lines of buffer.assume.noalias
                k = j
                while k + 1 < bc_idx and lines[k + 1].lstrip().startswith((":", "%")):
                    if "=" in lines[k + 1]:
                        break
                    k += 1
                prologue_after = k
                break

        # Detect body indentation
        body_indent = "  "
        for j in range(bo_idx + 1, bc_idx):
            s = lines[j]
            if s.strip() and not s.lstrip().startswith("//"):
                body_indent = s[: len(s) - len(s.lstrip())]
                break

        insert_after.setdefault(prologue_after, []).extend(
            _prologue_lines(body_indent, clock_mode)
        )

        for reg, s_idx, e_idx, ind in ki["regions"]:
            if reg.kind == "explicit":
                insert_after.setdefault(s_idx, []).extend(
                    _region_start_lines(ind, reg.region_id, clock_mode)
                )
                insert_before.setdefault(e_idx, []).extend(
                    _region_end_lines(ind, reg.region_id, reg.slot_u64_offset, clock_mode)
                )
            else:
                insert_before.setdefault(s_idx, []).extend(
                    _region_start_lines(ind, reg.region_id, clock_mode)
                )
                insert_after.setdefault(e_idx, []).extend(
                    _region_end_lines(ind, reg.region_id, reg.slot_u64_offset, clock_mode)
                )

    out_lines: List[str] = []
    for idx, orig in enumerate(lines):
        if idx in insert_before:
            out_lines.extend(insert_before[idx])
        out_lines.append(line_overrides.get(idx, orig))
        if idx in insert_after:
            out_lines.extend(insert_after[idx])

    out_text = "\n".join(out_lines) + ("\n" if source_text.endswith("\n") else "")
    probe_map = {
        "schema": "loom.probe_map.v1",
        "source_file": source_file,
        "clock_mode": clock_mode,
        "clock_mode_id": CLOCK_MODE_IDS[clock_mode],
        "default_freq_hz": 100_000_000 if clock_mode != "cycles" else 2_700_000_000,
        "num_regions": len(regions),
        "regions": [asdict(r) for r in regions],
    }
    return out_text, probe_map


def strip_probes(source_text: str) -> str:
    """Remove all LOOM_PROF injected blocks and launch param from .loom source."""
    out: List[str] = []
    skipping = False
    for line in source_text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(MARKER_BEGIN):
            skipping = True
            continue
        if stripped.startswith(MARKER_END):
            skipping = False
            continue
        if skipping:
            continue
        cleaned = re.sub(r",?\s*%__loom_prof_buf:\s*buffer\b", "", line)
        out.append(cleaned)
    return "\n".join(out) + ("\n" if source_text.endswith("\n") else "")


def check_prod_san_syms(
    hsaco_path: str,
    readelf: str = READELF_DEFAULT,
    objdump: str = OBJDUMP_DEFAULT,
) -> Dict:
    """Verify 0 sanitizer/probe symbols in a production HSACO artifact."""
    rc_s, out_s, err_s = _run_cmd([readelf, "--symbols", "--notes", hsaco_path])
    hits = sorted(set(_FORBIDDEN_PROD_SYM_RE.findall(out_s)))
    return {
        "rc": rc_s,
        "prod_san_syms": len(hits),
        "matched_symbols": hits,
        "stderr": err_s.strip()[:300],
    }


def _parse_notes_counts(notes_text: str) -> Dict[str, Dict[str, int]]:
    kernels: Dict[str, Dict[str, int]] = {}
    cur: Optional[Dict[str, int]] = None
    in_k = False
    for line in notes_text.splitlines():
        if line.strip() == "amdhsa.kernels:":
            in_k = True
            continue
        if not in_k:
            continue
        if re.match(r"^  - \.[a-z]", line):
            cur = {}
            kernels[f"__tmp_{len(kernels)}"] = cur
            continue
        if cur is None or line.startswith("        "):
            continue
        m = re.match(r"^    \.([a-z_0-9]+):\s+(.+?)\s*$", line)
        if m:
            k, v = m.group(1), m.group(2)
            try:
                cur[k] = int(v, 0)
            except ValueError:
                cur[k] = v  # type: ignore[assignment]
    named: Dict[str, Dict[str, int]] = {}
    for b in kernels.values():
        nm = b.get("name") or b.get("symbol")
        if isinstance(nm, str):
            named[nm] = b
    return named


def verify_probe_isa(
    orig_loom_path: str,
    clock_mode: str = "realtime",
    auto_loops: bool = True,
    kernel_filter: Optional[Sequence[str]] = None,
    target: str = GPU_TARGET_DEFAULT,
    loom_bin: str = LOOM_BIN_DEFAULT,
    readelf: str = READELF_DEFAULT,
    objdump: str = OBJDUMP_DEFAULT,
) -> Dict:
    """Compile baseline + probed + stripped .loom on CPU and verify ISA/VGPRs."""
    with open(orig_loom_path, "r", encoding="utf-8") as f:
        orig_src = f.read()

    probed_src, probe_map = inject_probes(
        orig_src,
        source_file=orig_loom_path,
        clock_mode=clock_mode,
        auto_loops=auto_loops,
        kernel_filter=kernel_filter,
    )
    stripped_src = strip_probes(probed_src)
    roundtrip_exact = stripped_src == orig_src

    loom_compile = os.path.join(loom_bin, "loom-compile")
    with tempfile.TemporaryDirectory(prefix="loom_probe_isa_") as td:
        base_loom = os.path.join(td, "base.loom")
        prob_loom = os.path.join(td, "probed.loom")
        base_hsaco = os.path.join(td, "base.hsaco")
        prob_hsaco = os.path.join(td, "probed.hsaco")
        base_rep = os.path.join(td, "base_report.json")
        prob_rep = os.path.join(td, "probed_report.json")

        with open(base_loom, "w", encoding="utf-8") as f:
            f.write(orig_src)
        with open(prob_loom, "w", encoding="utf-8") as f:
            f.write(probed_src)

        rc_b, _, err_b = _run_cmd([
            loom_compile, base_loom,
            f"--target={target}", "--format=amdgpu-hsaco",
            "--compile-report=summary", f"--compile-report-output={base_rep}",
            f"--output={base_hsaco}",
        ])
        rc_p, _, err_p = _run_cmd([
            loom_compile, prob_loom,
            f"--target={target}", "--format=amdgpu-hsaco",
            "--compile-report=summary", f"--compile-report-output={prob_rep}",
            f"--output={prob_hsaco}",
        ])

        result: Dict = {
            "source_file": orig_loom_path,
            "clock_mode": clock_mode,
            "num_regions": probe_map["num_regions"],
            "roundtrip_strip_exact": roundtrip_exact,
            "base_rc": rc_b,
            "probed_rc": rc_p,
            "base_stderr": err_b.strip()[-400:],
            "probed_stderr": err_p.strip()[-400:],
            "kernels": [],
            "probe_map": probe_map,
        }
        if rc_b != 0 or rc_p != 0:
            result["ok"] = False
            return result

        _, notes_b, _ = _run_cmd([readelf, "--notes", base_hsaco])
        _, notes_p, _ = _run_cmd([readelf, "--notes", prob_hsaco])
        _, dis_p, _ = _run_cmd([objdump, "-d", "--mcpu=gfx1151", prob_hsaco])
        prod_check = check_prod_san_syms(base_hsaco, readelf=readelf, objdump=objdump)

        nb = _parse_notes_counts(notes_b)
        np_ = _parse_notes_counts(notes_p)

        if os.path.exists(base_rep):
            with open(base_rep, "r", encoding="utf-8") as f:
                rep_b = json.load(f)
        else:
            rep_b = {}
        if os.path.exists(prob_rep):
            with open(prob_rep, "r", encoding="utf-8") as f:
                rep_p = json.load(f)
        else:
            rep_p = {}

        def _entry_map(rep: Dict) -> Dict[str, Dict]:
            rows = (rep.get("entries") or {}).get("rows") or []
            return {r.get("function", ""): r for r in rows}

        eb = _entry_map(rep_b)
        ep = _entry_map(rep_p)

        has_rt_insn = "s_sendmsg_rtn_b32" in dis_p
        has_cy_insn = "s_getreg_b32" in dis_p and "HW_REG_SHADER_CYCLES" in dis_p
        has_atomic = "global_atomic_add_u64" in dis_p

        max_vgpr_delta = 0
        any_occ_drop = False
        any_spill = False
        for kname, bm in nb.items():
            pm = np_.get(kname, {})
            bv = int(bm.get("vgpr_count", 0))
            pv = int(pm.get("vgpr_count", 0))
            bs = int(bm.get("sgpr_count", 0))
            ps = int(pm.get("sgpr_count", 0))
            vd = pv - bv
            if vd > max_vgpr_delta:
                max_vgpr_delta = vd

            bo = ((eb.get(kname) or {}).get("target_resources") or {}).get(
                "resident_subgroups_per_simd"
            )
            po = ((ep.get(kname) or {}).get("target_resources") or {}).get(
                "resident_subgroups_per_simd"
            )
            spills_p = int((ep.get(kname) or {}).get("allocation_spill_count") or 0)
            hazards_p = int((ep.get(kname) or {}).get("schedule_hazard_gap_count") or 0)
            if bo is not None and po is not None and po < bo:
                any_occ_drop = True
            if spills_p > 0:
                any_spill = True

            result["kernels"].append({
                "kernel": kname,
                "vgpr_base": bv,
                "vgpr_probed": pv,
                "vgpr_delta": vd,
                "sgpr_base": bs,
                "sgpr_probed": ps,
                "sgpr_delta": ps - bs,
                "waves_base": bo,
                "waves_probed": po,
                "spills_probed": spills_p,
                "hazards_probed": hazards_p,
                "private_bytes_probed": int(pm.get("private_segment_fixed_size", 0)),
            })

        result["isa_checks"] = {
            "has_realtime_insn": has_rt_insn,
            "has_cycles_insn": has_cy_insn,
            "has_atomic_add_u64": has_atomic,
            "max_vgpr_delta": max_vgpr_delta,
            "occupancy_unchanged": not any_occ_drop,
            "zero_spills": not any_spill,
            "prod_san_syms": prod_check["prod_san_syms"],
        }
        clock_ok = (
            (clock_mode == "realtime" and has_rt_insn)
            or (clock_mode == "cycles" and has_cy_insn)
            or (clock_mode == "both" and has_rt_insn and has_cy_insn)
        )
        result["ok"] = (
            rc_b == 0
            and rc_p == 0
            and roundtrip_exact
            and clock_ok
            and has_atomic
            and max_vgpr_delta <= 2
            and not any_occ_drop
            and not any_spill
            and prod_check["prod_san_syms"] == 0
        )
        return result


def pack_probe_buffer(
    slots: Sequence[Tuple[int, int, int, int]],
    clock_mode: str = "realtime",
    clock_freq_hz: int = 100_000_000,
    total_u64s: int = PROBE_BUF_U64S,
) -> bytes:
    """Build a binary LOOMPROF scratch buffer (useful for tests & offline replay)."""
    hdr = struct.pack(
        "<8Q",
        PROBE_MAGIC,
        PROBE_VERSION,
        CLOCK_MODE_IDS[clock_mode],
        clock_freq_hz,
        len(slots),
        0,
        0,
        0,
    )
    body = bytearray(hdr)
    for t0, cnt, aux, res in slots:
        body.extend(struct.pack("<4Q", t0, cnt, aux, res))
    pad = total_u64s * 8 - len(body)
    if pad > 0:
        body.extend(b"\x00" * pad)
    return bytes(body)


def parse_probe_buffer(raw: bytes, probe_map: Optional[Dict] = None) -> Dict:
    """Decode binary LOOMPROF buffer and join with probe_map.json."""
    if len(raw) < PROBE_HEADER_U64S * 8:
        raise ValueError(f"probe buffer too short: {len(raw)} bytes")
    magic, ver, cm_id, freq_hz, num_regions, flags, _, _ = struct.unpack_from("<8Q", raw, 0)
    if magic != PROBE_MAGIC:
        raise ValueError(f"invalid LOOMPROF magic: 0x{magic:016x}")
    if ver != PROBE_VERSION:
        raise ValueError(f"unsupported LOOMPROF version: {ver}")

    clock_mode = CLOCK_MODE_NAMES.get(cm_id, f"unknown({cm_id})")
    if freq_hz == 0 and probe_map:
        freq_hz = int(probe_map.get("default_freq_hz") or 100_000_000)

    rmap: Dict[int, Dict] = {}
    if probe_map:
        for r in probe_map.get("regions") or []:
            rmap[int(r["region_id"])] = r

    max_avail = (len(raw) - PROBE_HEADER_U64S * 8) // (PROBE_SLOT_U64S * 8)
    n = min(num_regions, max_avail)
    rows = []
    total_ticks_all = 0
    for rid in range(n):
        off = (PROBE_HEADER_U64S + rid * PROBE_SLOT_U64S) * 8
        total_ticks, sample_count, aux_ticks, _ = struct.unpack_from("<4Q", raw, off)
        total_ticks_all += total_ticks
        meta = rmap.get(rid, {})
        avg_ticks = (total_ticks / sample_count) if sample_count else 0.0
        avg_us = (avg_ticks * 1e6 / freq_hz) if (freq_hz and clock_mode != "cycles") else None
        avg_cycles = (
            avg_ticks
            if clock_mode == "cycles"
            else ((aux_ticks / sample_count) if (clock_mode == "both" and sample_count) else None)
        )
        rows.append({
            "region_id": rid,
            "kernel": meta.get("kernel", "unknown"),
            "name": meta.get("name", f"region_{rid}"),
            "file": meta.get("file", ""),
            "start_line": meta.get("start_line"),
            "end_line": meta.get("end_line"),
            "kind": meta.get("kind", "unknown"),
            "total_ticks": total_ticks,
            "sample_count": sample_count,
            "aux_ticks": aux_ticks,
            "avg_ticks": round(avg_ticks, 2),
            "avg_us": round(avg_us, 4) if avg_us is not None else None,
            "avg_cycles": round(avg_cycles, 2) if avg_cycles is not None else None,
        })

    for r in rows:
        r["pct_cycles"] = (
            round(100.0 * r["total_ticks"] / total_ticks_all, 2)
            if total_ticks_all > 0
            else 0.0
        )
    rows.sort(key=lambda x: x["total_ticks"], reverse=True)
    return {
        "schema": "loom.probe_dump.v1",
        "clock_mode": clock_mode,
        "clock_freq_hz": freq_hz,
        "num_regions": n,
        "total_ticks": total_ticks_all,
        "regions": rows,
    }
