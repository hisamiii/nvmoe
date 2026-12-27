#!/usr/bin/env python3
"""Offline CPU-only regression test for the #1091 v7.nc16 verify-K megakernel fix.

STRICTLY ZERO /dev/kfd, ZERO /dev/accel, ZERO GPU/NPU/Vulkan execution.
Pure source-level verification of runtime/nc16_verify_k.cc + wiring checks.

What this pins down (regression guards for the a5645aea live-gate failure):

1. K=1 path identity: every use_mega gate carries a k >= 2 lower bound, so
   NC16_VK_MEGAKERNEL=0 and =1 record the exact same dispatch sequence at
   K=1 (the pre-fix code routed K=1 into the persistent fused megakernels,
   which is the root cause of the live K=1 +9.6% regression).
2. Opt-in default: UseVkMegakernel() is disabled when NC16_VK_MEGAKERNEL is
   unset (pre-fix default-ON shipped the live +9.6%..+19.0% regression).
3. Dispatch/barrier reduction at K=4/8/16: a guard-aware statement parser
   walks the real mega vs baseline branches of VkTryRunV6Chained1Cb (MoE
   GDP/DSA blocks) and counts recorded dispatches/barriers with a reviewed
   per-helper weight table, asserting the fusion actually reduces them
   (mega < baseline, >= 30% fewer dispatches per MoE block type) and that
   the baseline serial 2*K DSA loop is replaced by a K-independent batched
   pair. gpu_submits cannot see any of this (it counts CB submits), which is
   why the new gpu_dispatches/gpu_barriers/vk_megakernel_blocks perf
   counters are wired through C++, runtime_bridge.py and
   tests/live_v6_verifyk_parity.py (checked here too).

Assumptions baked into the weight model (documented, v7.nc16 production):
  vk_max_k = 16, transpose kernel present, tap capture off, abliterate = 0,
  gdp_multi/dsa_multi use ks > 1 (KS=5 default per #1088), packed
  vk_v6_gdp_step present, vk_v6_hc_read_norm present, all 9 fused megakernel
  handles loaded. Helper internals were read from the same source file.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parents[1]
VERIFY_K = (ROOT / "runtime" / "nc16_verify_k.cc").read_text()
CORE = (ROOT / "runtime" / "nc16_decode_core.cc").read_text()
STEP_H = (ROOT / "runtime" / "nc16_decode_step.h").read_text()
BRIDGE = (ROOT / "engine" / "runtime_bridge.py").read_text()
ENGINE = (ROOT / "engine" / "model_engine.py").read_text()
PARITY = (ROOT / "tests" / "live_v6_verifyk_parity.py").read_text()

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    tag = "PASS" if ok else "FAIL"
    print(f"[{tag}] {name}" + (f" :: {detail}" if detail and not ok else ""))
    if not ok:
        FAILURES.append(name)
    return ok


# ---------------------------------------------------------------------------
# tiny c++ region extractor (brace matching on the real source)
# ---------------------------------------------------------------------------

def extract_function(src: str, signature: str) -> str:
    i = src.index(signature)
    j = src.index("{", i)
    depth = 0
    for k in range(j, len(src)):
        if src[k] == "{":
            depth += 1
        elif src[k] == "}":
            depth -= 1
            if depth == 0:
                return src[i:k + 1]
    raise ValueError(f"unbalanced function {signature}")


def extract_block(text: str, open_brace: int) -> tuple[str, int]:
    """return (block text incl braces, index just past closing brace)."""
    depth = 0
    for k in range(open_brace, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace:k + 1], k + 1
    raise ValueError("unbalanced block")


def split_top_level_args(call: str) -> list[str]:
    """split a call's argument list on top-level commas."""
    inner = call[call.index("(") + 1:call.rindex(")")]
    args, depth, cur = [], 0, ""
    for ch in inner:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            args.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        args.append(cur.strip())
    return args


# ---------------------------------------------------------------------------
# guard-aware statement walker
# ---------------------------------------------------------------------------

CALL_RE = re.compile(
    r"\b(VkDispatch\w+|VkMaybeCaptureTap|VkCaptureTapRows|Dispatch)\s*\(")

# recognized guard expressions -> python lambda over the K-model
GUARDS = {
    "use_xt": lambda m: m["use_xt"],
    "need_rin_xt": lambda m: m["need_rin_xt"],
    "direct_xt": lambda m: m["direct_xt"],
    "use_xt && !direct_xt": lambda m: m["use_xt"] and not m["direct_xt"],
}


def norm_guard(expr: str) -> str:
    return re.sub(r"\s+", " ", expr.strip())


def walk_calls(region: str, model: dict) -> list[dict]:
    """walk a region, tracking if/else guards, return recording calls with
    their active guard stack. raises on unrecognized guard shapes."""
    calls = []
    stack: list[dict] = []  # {depth, guard, active}
    depth = 0
    i = 0
    n = len(region)
    while i < n:
        m = CALL_RE.match(region, i)
        if m:
            # balanced-paren call extraction
            j = region.index("(", i)
            d = 0
            k = j
            while k < n:
                if region[k] == "(":
                    d += 1
                elif region[k] == ")":
                    d -= 1
                    if d == 0:
                        break
                k += 1
            call = region[i:k + 1]
            active = all(f["active"] for f in stack)
            calls.append({"name": m.group(1), "call": call, "pos": i,
                          "active": active,
                          "guards": [f["guard"] for f in stack if f["active"]]})
            i = k + 1
            continue
        # if / else tracking
        mi = re.match(r"\s*if\s*\((.*?)\)\s*\{", region[i:], re.S)
        if mi and region[i:].lstrip().startswith("if"):
            expr = norm_guard(mi.group(1))
            # only track guards we model; structural ifs (error checks) ignored
            if expr in GUARDS:
                brace = region.index("{", i + mi.start())
                stack.append({"depth": depth + 1, "guard": expr,
                              "active": bool(GUARDS[expr](model))})
                depth += 1
                i = brace + 1
                continue
        me = re.match(r"\s*\}\s*else\s*\{", region[i:])
        if me:
            if stack and stack[-1]["depth"] == depth:
                stack[-1]["active"] = not stack[-1]["active"]
            depth -= 1  # closing brace of the if-body
            depth += 1  # opening brace of the else-body
            i += me.end()
            continue
        ch = region[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            while stack and stack[-1]["depth"] > depth:
                stack.pop()
        i += 1
    return calls


# ---------------------------------------------------------------------------
# helper weight model (dispatches, barriers) — internals read from source
# ---------------------------------------------------------------------------

def lit_int(arg: str, model: dict):
    """evaluate a barrier argument: literal, or use_xt ? 0 : 1 shape."""
    a = norm_guard(arg)
    if re.fullmatch(r"\d+", a):
        return int(a)
    m = re.fullmatch(r"use_xt \? (\d+) : (\d+)", a)
    if m:
        return int(m.group(1)) if model["use_xt"] else int(m.group(2))
    raise ValueError(f"unmodeled barrier arg: {a}")


def call_weight(name: str, args: list[str], model: dict) -> tuple[int, int]:
    """returns (dispatches, barriers) for one recording call."""
    K = model["K"]
    if name in ("VkMaybeCaptureTap", "VkCaptureTapRows"):
        return 0, 0  # tap capture off in this model
    if name == "VkDispatchMaybeAbliterate":
        return 0, 0  # abliterate = 0 in the parity protocol
    if name == "Dispatch":
        return 1, lit_int(args[-1], model)
    if name == "VkDispatchV6TransposeX":
        return 1, lit_int(args[-1], model)
    if name == "VkDispatchV6GpuRouteBucket":
        return 1, lit_int(args[-1], model)
    if name == "VkDispatchV6Dwz48Only":
        return 1, lit_int(args[-1], model)
    if name in ("VkDispatchReadStreamsRmsNorm", "VkDispatchReadStreamsRmsNormDual",
                "VkDispatchReadStreamsRmsNormXt"):
        # v7: vk_v6_hc_read_norm present -> single batched dispatch
        return 1, lit_int(args[-1], model)
    if name == "VkDispatchV6Combine":
        return 1, lit_int(args[-1], model)
    if name == "VkDispatchV7Shk2Fused":
        # signature ends (int barrier_after, bool x_already_transposed);
        # call sites always pass use_xt/can_direct_xt as x_already, and the
        # internal need_xt condition equals use_xt, so the internal transpose
        # never fires: exactly 1 dispatch.
        x_already = norm_guard(args[-1])
        if x_already not in ("use_xt", "can_direct_xt"):
            raise ValueError(f"unmodeled V7Shk2Fused x_already: {x_already}")
        return 1, lit_int(args[-2], model)
    if name == "VkDispatchV6Shk2KsplitOnly":
        # same x_already argument shape as V7Shk2Fused at these call sites
        x_already = norm_guard(args[-1])
        if x_already != "use_xt":
            raise ValueError(f"unmodeled KsplitOnly x_already: {x_already}")
        return 1, lit_int(args[-2], model)
    if name == "VkDispatchV6Shk2Multi":
        # ks > 1 (KS=5 default #1088) -> ksplit dispatch (internal barrier 1)
        # + combine dispatch (barrier_after arg); internal transpose never
        # fires because call sites pass use_xt as x_already.
        x_already = norm_guard(args[-1])
        if x_already != "use_xt":
            raise ValueError(f"unmodeled Shk2Multi x_already: {x_already}")
        return 2, 1 + lit_int(args[-2], model)
    if name == "VkDispatchGdpStepXt":
        return 1, 1  # internal Dispatch(..., 12, 1)
    if name == "VkDispatchGdpStepSeq":
        # packed (vk_gdp_packed_mask set by the preceding multi dispatch) and
        # vk_v6_gdp_step present -> 1 batched dispatch, internal barrier 1.
        # at K=1 the per-t loop path runs once: also 1 dispatch, barrier 1.
        return 1, 1
    if name == "VkDispatchDsaBatched":
        # kv_append (internal barrier 1) + decode_causal (barrier_after arg)
        return 2, 1 + lit_int(args[-1], model)
    raise ValueError(f"unmodeled call: {name}")


def count_region(region: str, model: dict) -> tuple[int, int]:
    """count dispatches/barriers in a region, honoring guards and the
    baseline serial `for (t < k_init)` DSA loop (2 dispatches per iteration)."""
    total_d = total_b = 0
    # detect k_init loops and count their enclosed direct Dispatch calls
    loop_spans = []
    for m in re.finditer(r"for \(uint32_t t = 0; t < k_init; \+\+t\) \{", region):
        body, end = extract_block(region, region.index("{", m.start()))
        loop_spans.append((m.start(), end, body))
    calls = walk_calls(region, model)
    for c in calls:
        if not c["active"]:
            continue
        # skip calls inside k_init loops here; handled below with K multiplier
        in_loop = any(s <= c["pos"] < e for s, e, _ in loop_spans)
        if in_loop:
            continue
        d, b = call_weight(c["name"], split_top_level_args(c["call"]), model)
        total_d += d
        total_b += b
    for s, e, body in loop_spans:
        inner = walk_calls(body, model)
        per_iter_d = per_iter_b = 0
        for c in inner:
            if not c["active"]:
                continue
            d, b = call_weight(c["name"], split_top_level_args(c["call"]), model)
            per_iter_d += d
            per_iter_b += b
        total_d += per_iter_d * model["K"]
        total_b += per_iter_b * model["K"]
    return total_d, total_b


# ---------------------------------------------------------------------------
# branch extraction from the real VkTryRunV6Chained1Cb
# ---------------------------------------------------------------------------

def moe_branches():
    func = extract_function(VERIFY_K, "int DecodeContext::VkTryRunV6Chained1Cb")
    mega_if = func.index("if (use_mega) {")
    mega_body, mega_end = extract_block(func, func.index("{", mega_if))
    # mega branch must terminate with continue; INSIDE the block, so the
    # baseline code below only runs when !use_mega (structural K=1 identity)
    has_continue = "continue;" in mega_body[-120:]
    final = func.index("Final readout + Weighted Penumbra lm_head")
    baseline_region = func[mega_end:final]

    def split_gdp_dsa(region: str):
        g = region.index("if (b.ltype == NC16_BLOCK_SHORTCUT_MOE_GDP) {")
        head = region[:g]
        gdp_body, gdp_end = extract_block(region, region.index("{", g))
        rest = region[gdp_end:]
        m = re.match(r"\s*else\s*\{", rest)
        if not m:
            raise ValueError("expected else { after GDP block")
        dsa_body, dsa_end = extract_block(rest, rest.index("{", m.start()))
        tail = rest[dsa_end:]
        return head, gdp_body, dsa_body, tail

    m_head, m_gdp, m_dsa, m_tail = split_gdp_dsa(mega_body)
    b_head, b_gdp, b_dsa, b_tail = split_gdp_dsa(baseline_region)
    return {
        "mega": {"head": m_head, "gdp": m_gdp, "dsa": m_dsa, "tail": m_tail},
        "base": {"head": b_head, "gdp": b_gdp, "dsa": b_dsa, "tail": b_tail},
        "mega_has_continue": has_continue,
    }


def k_model(K: int, mega: bool) -> dict:
    use_xt = K >= 5  # transpose kernel present (v7 production)
    direct_xt = mega and use_xt  # vk_max_k = 16 >= kt_pad, tap off
    return {
        "K": K,
        "use_xt": use_xt,
        "direct_xt": direct_xt,
        "need_rin_xt": use_xt and not direct_xt,
    }


def count_moe_block(branches: dict, kind: str, block: str, K: int) -> tuple[int, int]:
    """kind in {mega, base}; block in {gdp, dsa}."""
    model = k_model(K, mega=(kind == "mega"))
    r = branches[kind]
    d = b = 0
    for part in ("head", block, "tail"):
        dd, bb = count_region(r[part], model)
        d += dd
        b += bb
    return d, b


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------

def test_gates():
    gates = re.findall(r"const bool use_mega = ([^;]+);", VERIFY_K)
    check("three use_mega gates present", len(gates) == 3, f"found {len(gates)}")
    for g in gates:
        check("gate has k>=2 lower bound (#1091 K=1 fix)",
              ">= 2u" in g, g.strip()[:90])
    # evaluate gates at K=1 with megakernel env ON, handles present, tap off:
    # every conjunct except the k bound is satisfiable, so the k bound alone
    # must veto K=1.
    for g in gates:
        vetoes_k1 = ("k_cur >= 2u" in g) or ("k_init >= 2u" in g)
        check("gate vetoes K=1", vetoes_k1, g.strip()[:90])


def test_opt_in_default():
    m = re.search(r"bool DecodeContext::UseVkMegakernel\(\) const \{(.*?)\n\}",
                  VERIFY_K, re.S)
    check("UseVkMegakernel found", m is not None)
    body = m.group(1)
    lam = re.search(r"return ([^;]+);", body).group(1)
    # translate the lambda return expression for env simulation
    check("opt-in: env unset disables megakernel (#1091)",
          "e && e[0] != '\\0'" in lam, lam)
    check("opt-in: explicit '0' disables", "e[0] == '0'" in lam, lam)
    # simulate: unset -> False, "0" -> False, "1" -> True
    def sim(e):
        if e is None:
            return False
        return bool(e) and e[0] != "\0" and not (e[0] == "0" and len(e) == 1)
    check("sim unset -> off", sim(None) is False)
    check("sim '0' -> off", sim("0") is False)
    check("sim '1' -> on", sim("1") is True)


def test_k1_identity():
    branches = moe_branches()
    check("mega branch terminates with continue (baseline only when !use_mega)",
          branches["mega_has_continue"])
    # at K=1 every use_mega gate is false (test_gates), so BOTH env=0 and
    # env=1 record the baseline branch: identical sequence by construction.
    # the check below proves the veto is load-bearing: if the gate did not
    # veto K=1 (the pre-#1091-fix behavior), the recorded path would differ.
    for block in ("gdp", "dsa"):
        bd, bb = count_moe_block(branches, "base", block, 1)
        md, mb = count_moe_block(branches, "mega", block, 1)
        check(f"K=1 {block}: megakernel path would differ from baseline "
              "(gate veto is load-bearing)", (md, mb) != (bd, bb),
              f"mega {md}d/{mb}b vs base {bd}d/{bb}b")
        print(f"  K=1 {block}: baseline(executed at K=1 in BOTH env configs) "
              f"{bd}d/{bb}b; vetoed mega path would have been {md}d/{mb}b")
    # non-MoE blocks: both VkRecordNonMoeBlock gates veto K=1 (test_gates),
    # so their if(use_mega)/else also takes else in both configs.
    nm = extract_function(VERIFY_K, "int DecodeContext::VkRecordNonMoeBlock")
    check("non-MoE block has if(use_mega)/else structure",
          nm.count("if (use_mega)") >= 2)


def test_reduction():
    branches = moe_branches()
    print("  per-MoE-block recorded dispatches/barriers (static model):")
    print("  K    block  baseline        megakernel      delta")
    ok_all = True
    for K in (4, 8, 16):
        for block in ("gdp", "dsa"):
            bd, bb = count_moe_block(branches, "base", block, K)
            md, mb = count_moe_block(branches, "mega", block, K)
            red = 100.0 * (bd - md) / bd
            bred = 100.0 * (bb - mb) / bb if bb else 0.0
            print(f"  K={K:<3} {block:<5} {bd:3d}d/{bb:3d}b      "
                  f"{md:3d}d/{mb:3d}b      {red:5.1f}%d/{bred:5.1f}%b")
            ok_all &= check(f"K={K} {block}: mega fewer dispatches", md < bd,
                            f"{md} vs {bd}")
            ok_all &= check(f"K={K} {block}: >=30% fewer dispatches",
                            red >= 30.0, f"{red:.1f}%")
            ok_all &= check(f"K={K} {block}: mega fewer barriers", mb < bb,
                            f"{mb} vs {bb}")
    # mechanistic claims: baseline DSA serial loop scales 2*K, mega batched
    # pair is K-independent. above the K>=5 use_xt threshold the ONLY
    # K-scaling left in the baseline DSA block is the serial 2*K loop.
    b4, _ = count_moe_block(branches, "base", "dsa", 4)
    b8, _ = count_moe_block(branches, "base", "dsa", 8)
    b16, _ = count_moe_block(branches, "base", "dsa", 16)
    check("baseline DSA block scales 2*K above the use_xt threshold "
          "(serial loop)", (b16 - b8) == 2 * (16 - 8),
          f"{b4},{b8},{b16}")
    check("baseline DSA block grows from K=4 to K=8 (serial loop + "
          "use_xt threshold transposes)", b8 - b4 == 2 * (8 - 4) + 5,
          f"{b4},{b8},{b16}")
    m4, _ = count_moe_block(branches, "mega", "dsa", 4)
    m8, _ = count_moe_block(branches, "mega", "dsa", 8)
    m16, _ = count_moe_block(branches, "mega", "dsa", 16)
    check("mega DSA block dispatch count K-independent (batched)",
          m4 == m8 == m16, f"{m4},{m8},{m16}")
    g4, _ = count_moe_block(branches, "mega", "gdp", 4)
    g8, _ = count_moe_block(branches, "mega", "gdp", 8)
    g16, _ = count_moe_block(branches, "mega", "gdp", 16)
    check("mega GDP block dispatch count K-independent (direct x_T kills "
          "standalone transposes)", g4 == g8 == g16, f"{g4},{g8},{g16}")
    return ok_all


def test_wiring():
    check("perf struct has gpu_dispatches",
          "uint64_t gpu_dispatches;" in STEP_H)
    check("perf struct has gpu_barriers", "uint64_t gpu_barriers;" in STEP_H)
    check("perf struct has vk_megakernel_blocks",
          "uint64_t vk_megakernel_blocks;" in STEP_H)
    check("Dispatch choke point counts dispatches",
          "perf.gpu_dispatches++;" in CORE)
    check("Dispatch choke point counts barriers",
          "if (barrier_after) perf.gpu_barriers++;" in CORE)
    check("bridge ctypes struct appends gpu_dispatches",
          '("gpu_dispatches", ctypes.c_uint64)' in BRIDGE)
    check("bridge ctypes struct appends gpu_barriers",
          '("gpu_barriers", ctypes.c_uint64)' in BRIDGE)
    check("bridge ctypes struct appends vk_megakernel_blocks",
          '("vk_megakernel_blocks", ctypes.c_uint64)' in BRIDGE)
    check("bridge perf_stats exposes gpu_dispatches",
          '"gpu_dispatches": int(st.gpu_dispatches)' in BRIDGE)
    check("bridge perf_stats exposes vk_megakernel_blocks",
          '"vk_megakernel_blocks": int(st.vk_megakernel_blocks)' in BRIDGE)
    check("parity harness keep-list reads gpu_dispatches",
          '"gpu_dispatches", "gpu_barriers", "vk_megakernel_blocks"' in PARITY)
    check("parity harness e2e deltas read gpu_dispatches",
          'delta("gpu_dispatches")' in PARITY)
    check("model_engine loud warning on failed megakernel activation",
          "will NOT activate" in ENGINE and "NC16_VK_MEGAKERNEL" in ENGINE)
    check("megakernel blocks counter incremented at gates",
          VERIFY_K.count("perf.vk_megakernel_blocks++;") == 3,
          f"count={VERIFY_K.count('perf.vk_megakernel_blocks++;')}")


def main() -> int:
    print("== #1091 offline megakernel regression test (CPU-only, no GPU) ==")
    test_gates()
    test_opt_in_default()
    test_k1_identity()
    test_reduction()
    test_wiring()
    if FAILURES:
        print(f"\n{len(FAILURES)} FAILURES: {FAILURES}")
        return 1
    print("\nALL CHECKS PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
