#!/usr/bin/env python3
"""Offline model for async QD=3+ NVMe prefetch + token-by-expert coalescing.

Reads the captured live profile `results/loom_prof_npu_zero_cpu_live.json`,
measures the real O_DIRECT io_uring bandwidth with `runtime/build/test_uring_rls`,
and computes modeled tok/s at L=4k/8k/32k when NVMe reads are overlapped with
NPU execution via NVME_RING[0..2]. Also audits the Strike 5 <=48 KiB L1 ELF
compile reports and models token-by-expert coalesced expert-read savings.

Strictly offline: never opens /dev/kfd, /dev/dri/*, or /dev/accel/*.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROFILE = ROOT / "results" / "loom_prof_npu_zero_cpu_live.json"
OUT_JSON = ROOT / "results" / "npu_zero_cpu_async_model.json"
KDIR = ROOT / "runtime" / "build" / "npu_kernels"
TEST_URING = ROOT / "runtime" / "build" / "test_uring_rls"

sys.path.insert(0, str(ROOT))
from engine.npu_prefill_child import (  # noqa: E402
    STRIKE5_ZCPU_KERNELS,
    ZERO_CPU_FWD_KERNELS,
    ZERO_CPU_VLIW_CODEC_KERNELS,
)


def measure_io_uring_gbps() -> float:
    if not TEST_URING.is_file():
        return 0.0
    r = subprocess.run(
        [str(TEST_URING), "/tmp"],
        capture_output=True,
        text=True,
        env=dict(os.environ),
    )
    m = re.search(r"O_DIRECT QD=64 read .* -> ([0-9.]+) GB/s", r.stdout)
    if not m:
        raise RuntimeError(f"could not parse test_uring_rls output:\n{r.stdout[-1000:]}")
    return float(m.group(1))


def audit_reports(names: tuple[str, ...], l1_cap: int | None = None) -> dict:
    ok = 0
    max_haz = 0
    max_spills = 0
    max_code = 0
    max_l1 = 0
    missing = []
    for name in names:
        rep_p = KDIR / f"{name}.report.json"
        if not rep_p.is_file():
            missing.append(name)
            continue
        rep = json.loads(rep_p.read_text())
        st = rep.get("status", {})
        if st.get("code") != 0 or st.get("name") != "OK":
            missing.append(name)
            continue
        haz = int(rep.get("schedule", {}).get("hazard_gap_count", 0))
        spills = int(rep.get("allocation", {}).get("spill_count", 0))
        p0 = (rep.get("pipeline_plans") or [{}])[0]
        code = int(p0.get("maximum_worker_code_byte_count", 0))
        l1 = 0
        for m in p0.get("memories", {}).get("rows", []):
            if int(m.get("placement", {}).get("y", 0)) >= 2:
                l1 = max(l1, int(m.get("occupied_byte_count", 0)))
        max_haz = max(max_haz, haz)
        max_spills = max(max_spills, spills)
        max_code = max(max_code, code)
        max_l1 = max(max_l1, l1)
        if l1_cap is not None and l1 > l1_cap:
            missing.append(f"{name}:L1={l1}>{l1_cap}")
        else:
            ok += 1
    return {
        "count": len(names),
        "ok": ok,
        "missing_or_failed": missing,
        "max_hazards": max_haz,
        "max_spills": max_spills,
        "max_code_bytes": max_code,
        "max_core_l1_bytes": max_l1,
        "l1_cap_bytes": l1_cap,
    }


def main() -> None:
    prof = json.loads(PROFILE.read_text())
    io_gbps = measure_io_uring_gbps()
    bench = prof["live_wired_zcpu_graph_bench"]
    routing = json.loads((ROOT / "results" / "npu_zero_cpu_prefill_live.json").read_text())
    unique_experts_all_layers = int(routing["routing_stats"]["4096"]["cold_experts"])
    n_moe_layers = 28
    topk = 10

    modeled = {}
    for L in (4096, 8192, 32768):
        row = bench[str(L)]
        total_ns = int(row["timing"]["total_wall_ns"])
        nvme_ns = int(row["timing"]["nvme_iouring_ns"])
        nvme_bytes = int(row["timing"]["nvme_bytes_read"])
        npu_compute_ns = max(0, total_ns - nvme_ns)
        nvme_async_ns = int((nvme_bytes / (io_gbps * 1e9)) * 1e9) if io_gbps > 0 else nvme_ns
        modeled_wall_ns = max(npu_compute_ns, nvme_async_ns)
        modeled_tok_s = L / (modeled_wall_ns / 1e9) if modeled_wall_ns > 0 else 0.0
        token_major_reads = L * topk * n_moe_layers
        coalesced_reads = unique_experts_all_layers
        reads_saved = max(0, token_major_reads - coalesced_reads)
        modeled[str(L)] = {
            "baseline_exec_ms": row["exec_ms"],
            "baseline_tok_per_s": row["tok_per_s"],
            "baseline_nvme_ms": nvme_ns / 1e6,
            "baseline_nvme_gbps": row["nvme_gbps"],
            "npu_compute_ms": npu_compute_ns / 1e6,
            "nvme_async_ms_at_measured_gbps": nvme_async_ns / 1e6,
            "modeled_wall_ms": modeled_wall_ns / 1e6,
            "modeled_tok_per_s": modeled_tok_s,
            "modeled_speedup_vs_baseline": modeled_tok_s / row["tok_per_s"],
            "coalesce_token_major_expert_reads": token_major_reads,
            "coalesce_unique_expert_reads": coalesced_reads,
            "coalesce_reads_saved": reads_saved,
            "coalesce_reads_saved_pct": 100.0 * reads_saved / token_major_reads,
        }

    out = {
        "schema": "nc16.npu_zero_cpu_async_model.v1",
        "io_uring_odirect_gbps_measured": io_gbps,
        "assumptions": {
            "nvme_overlap": "full overlap of QD=3+ NVME_RING[0..2] prefetch with NPU compute",
            "coalescing": "token-by-expert bucketing reads each active expert slab once per chunk",
            "unique_experts_all_layers": unique_experts_all_layers,
            "n_moe_layers": n_moe_layers,
            "topk": topk,
        },
        "modeled": modeled,
        "elf_gates": {
            "zero_cpu_fwd_29": audit_reports(ZERO_CPU_FWD_KERNELS),
            "vliw_codecs_7": audit_reports(ZERO_CPU_VLIW_CODEC_KERNELS),
            "strike5_l1_48k_16": audit_reports(STRIKE5_ZCPU_KERNELS, l1_cap=49152),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"io_uring O_DIRECT measured: {io_gbps:.2f} GB/s")
    for L in (4096, 8192, 32768):
        m = modeled[str(L)]
        print(
            f"L={L:5d}: baseline={m['baseline_tok_per_s']:.1f} tok/s -> "
            f"modeled={m['modeled_tok_per_s']:.1f} tok/s "
            f"({m['modeled_speedup_vs_baseline']:.3f}x), "
            f"coalesce reads {m['coalesce_token_major_expert_reads']} -> "
            f"{m['coalesce_unique_expert_reads']} "
            f"(-{m['coalesce_reads_saved_pct']:.2f}%)"
        )
    for k, v in out["elf_gates"].items():
        print(
            f"{k}: ok={v['ok']}/{v['count']} haz={v['max_hazards']} "
            f"spills={v['max_spills']} code={v['max_code_bytes']} "
            f"l1={v['max_core_l1_bytes']}"
        )


if __name__ == "__main__":
    main()
