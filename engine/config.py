"""Architecture geometry, 72-sublayer schedule, RSS budget, and hardware guards."""

from __future__ import annotations

import dataclasses
import os
import resource
import subprocess
from pathlib import Path
from typing import List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_MODEL_DIR = Path(
    "/home/q/Downloads/NemoChonk-Nano-95B-A7B-MXFP4/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL"
)
DEFAULT_NC16_PATH = Path(
    "/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v7.nc16"
)
DEFAULT_TEKKEN_PATH = DEFAULT_SOURCE_MODEL_DIR / "tekken.json"
DEFAULT_HSACO_DIR = REPO_ROOT / "runtime" / "build" / "kernels"

# Hard non-negotiable memory limits (flowz13, 0 swap).
HARD_RSS_CAP_GIB = 16.0
MAX_DENSE_RAM_GIB = 6.0
DEFAULT_EXPERT_CACHE_GIB = 10.5  # Auto-clamped truthfully inside <= 16.00 GiB total RAM
MIN_EXPERT_CACHE_GIB = 0.25

# Exact NemoChonk-Nano-95B-A7B hybrid 72-sublayer pattern:
#   32 GDP (M) + 8 DSA (*) + 28 Shortcut-MoE (E) + 4 dense MLP (-) = 72 sublayers (44 blocks)
HYBRID_LAYER_PATTERN = (
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
)

# Exact MXFP4 E2M1 integer table (2x value; E8M0 half-scale cancels the factor of 2).
KVALUES_MXFP4_I32 = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]


@dataclasses.dataclass(frozen=True)
class ModelConfig:
    dim: int = 3072
    n_streams: int = 3
    n_sublayers: int = 72
    n_blocks: int = 44
    n_gdp_layers: int = 32
    n_dsa_layers: int = 8
    n_moe_layers: int = 28
    n_dense_mlp_layers: int = 4
    vocab_size: int = 262144
    rms_eps: float = 1e-5
    clamp_relu2: float = 16.0
    max_forget: float = 0.1

    # MoE
    n_experts: int = 512
    topk: int = 10
    route_scale: float = 3.16
    expert_latent_dim: int = 768
    expert_hidden_dim: int = 4096
    shared_hidden_dim: int = 4096
    dense_ffn_dim: int = 12288

    # GDP
    gdp_heads: int = 24
    gdp_groups: int = 24
    gdp_kdim: int = 128
    gdp_vdim: int = 64
    gdp_hh: int = 3
    gdp_conv_k: int = 4
    gdp_norm_eps: float = 1e-5
    l2_eps: float = 1e-6

    # DSA
    dsa_heads: int = 16
    dsa_kv_heads: int = 1
    dsa_head_dim: int = 256
    dsa_topk: int = 2048
    dsa_idx_heads: int = 4
    dsa_idx_dim: int = 128
    dsa_norm_eps: float = 1e-6
    dsa_kv_bytes_per_tok_per_layer: int = 512  # 256 FP8 K + 256 FP8 V (or scale-packed)
    dsa_kv_tokens_per_page: int = 64           # 32 KiB per page
    dsa_hot_ram_cap_bytes: int = 24 * 1024 * 1024   # 24 MiB hot window (49K tokens; +104 MiB reclaimed for expert pool)

    # GDP prefix checkpoint bytes:
    # 32 GDP layers * (24*128*64 bf16 state + 16896*3 bf16 conv) = 15.67 MiB
    # Pure BF16 recurrent state (32*24*128*64*2) = 12.0 MiB + 3.09 MiB conv = 15.09 MiB!
    gdp_ckpt_state_bytes: int = (
        32 * (24 * 128 * 64 + (4608 + 9216 + 3072) * 3) * 2
    )  # 15,826,944 B = 15.09375 MiB (~15.1 MiB)


@dataclasses.dataclass(frozen=True)
class SublayerSpec:
    block_idx: int
    sub_idx: int
    ltype: str  # "linear_attention", "mlp", "shortcut_moe_attn", "shortcut_moe_gdp"
    gdp_idx: int = -1
    dsa_idx: int = -1
    moe_idx: int = -1
    mlp_idx: int = -1


def parse_layer_schedule(pattern: str = HYBRID_LAYER_PATTERN) -> List[SublayerSpec]:
    """Parses the exact 72-sublayer / 44-block hybrid schedule."""
    specs: List[SublayerSpec] = []
    i = 0
    block_idx = 0
    sub_idx = 0
    gdp_idx = 0
    dsa_idx = 0
    moe_idx = 0
    mlp_idx = 0

    while i < len(pattern):
        sym = pattern[i]
        fol = pattern[i + 1 : i + 2]
        if sym == "M" and fol == "E":
            specs.append(
                SublayerSpec(
                    block_idx=block_idx,
                    sub_idx=sub_idx,
                    ltype="shortcut_moe_gdp",
                    gdp_idx=gdp_idx,
                    moe_idx=moe_idx,
                )
            )
            gdp_idx += 1
            moe_idx += 1
            sub_idx += 2
            i += 2
        elif sym == "*" and fol == "E":
            specs.append(
                SublayerSpec(
                    block_idx=block_idx,
                    sub_idx=sub_idx,
                    ltype="shortcut_moe_attn",
                    dsa_idx=dsa_idx,
                    moe_idx=moe_idx,
                )
            )
            dsa_idx += 1
            moe_idx += 1
            sub_idx += 2
            i += 2
        elif sym == "M":
            specs.append(
                SublayerSpec(
                    block_idx=block_idx,
                    sub_idx=sub_idx,
                    ltype="linear_attention",
                    gdp_idx=gdp_idx,
                )
            )
            gdp_idx += 1
            sub_idx += 1
            i += 1
        elif sym == "-":
            specs.append(
                SublayerSpec(
                    block_idx=block_idx,
                    sub_idx=sub_idx,
                    ltype="mlp",
                    mlp_idx=mlp_idx,
                )
            )
            mlp_idx += 1
            sub_idx += 1
            i += 1
        else:
            raise ValueError(f"unexpected pattern symbol {sym!r} at {i}")
        block_idx += 1

    assert sub_idx == 72, f"expected 72 sublayers, got {sub_idx}"
    assert len(specs) == 44, f"expected 44 blocks, got {len(specs)}"
    assert gdp_idx == 32 and dsa_idx == 8 and moe_idx == 28 and mlp_idx == 4
    return specs


def _read_proc_status_kb(field: str) -> int:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(field + ":"):
                return int(line.split()[1])
    except OSError:
        pass
    return 0


def process_rss_gib() -> float:
    """Current resident set size (VmRSS) in GiB."""
    kb = _read_proc_status_kb("VmRSS")
    if kb > 0:
        return kb / (1024.0 * 1024.0)
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def process_hwm_gib() -> float:
    """Peak resident set size (VmHWM) in GiB."""
    kb = _read_proc_status_kb("VmHWM")
    if kb > 0:
        return kb / (1024.0 * 1024.0)
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def assert_rss_within_cap(cap_gib: float = HARD_RSS_CAP_GIB, tag: str = "") -> Tuple[float, float]:
    rss = process_rss_gib()
    hwm = process_hwm_gib()
    if rss > cap_gib or hwm > cap_gib:
        raise MemoryError(
            f"[{tag}] RSS budget exceeded: VmRSS={rss:.3f} GiB, VmHWM={hwm:.3f} GiB > cap {cap_gib:.2f} GiB"
        )
    return rss, hwm


def read_gpu_sensors() -> dict:
    """Reads AMD gfx1151 sysfs gpu_busy_percent and power_dpm_force_performance_level."""
    info = {"gpu_busy_percent": -1, "dpm_level": "unknown", "card": ""}
    for card in sorted(Path("/sys/class/drm").glob("card*/device")):
        busy_p = card / "gpu_busy_percent"
        dpm_p = card / "power_dpm_force_performance_level"
        if busy_p.exists() and dpm_p.exists():
            try:
                info["card"] = card.parent.name
                info["gpu_busy_percent"] = int(busy_p.read_text().strip())
                info["dpm_level"] = dpm_p.read_text().strip()
                break
            except OSError:
                pass
    return info


def check_gpu_available_for_live_run() -> Tuple[bool, str]:
    """Checks hardware coordination: DPM == auto, gpu_busy_percent == 0, no conflicting GPU procs."""
    sensors = read_gpu_sensors()
    if sensors["dpm_level"] not in ("auto", "unknown"):
        return False, f"DPM level is {sensors['dpm_level']!r}, must be 'auto'"
    if sensors["gpu_busy_percent"] > 5:
        return False, f"GPU busy is {sensors['gpu_busy_percent']}% (another workload active)"

    my_pid = str(os.getpid())
    # Check fuser /dev/kfd so we never contend with sibling GPU jobs (e.g. #843)
    kfd = Path("/dev/kfd")
    if kfd.exists():
        fuser_r = subprocess.run(
            ["fuser", "/dev/kfd"], capture_output=True, text=True, check=False
        )
        pids = [p.strip() for p in fuser_r.stdout.split() if p.strip() and p.strip() != my_pid]
        if pids:
            return False, f"/dev/kfd held by other PIDs: {','.join(pids)}"

    proc = subprocess.run(["ps", "-ef"], capture_output=True, text=True, check=False)
    for line in proc.stdout.splitlines():
        if 'HIP_VISIBLE_DEVICES=""' in line or "HIP_VISIBLE_DEVICES= " in line:
            continue
        if any(
            k in line
            for k in ("cat3_build", "test_tans", "bench_tans", "loom-serve", "loom-benchmark", "vllm", "llama-server")
        ):
            parts = line.split()
            if len(parts) > 1 and parts[1] != my_pid and "grep" not in line:
                return False, f"conflicting GPU process active: {line.strip()[:120]}"
    return True, "ok"


def check_npu_available(require_gpu_idle: bool = True) -> Tuple[bool, str]:
    """Checks if /dev/accel/accel0 is free (fuser) and GPU is idle (gpu_busy == 0%, DPM == auto)."""
    accel = Path("/dev/accel/accel0")
    if not accel.exists():
        return False, "/dev/accel/accel0 not present"
    if not os.access(accel, os.R_OK | os.W_OK):
        return False, "/dev/accel/accel0 not readable/writable"

    my_pid = str(os.getpid())
    fuser_r = subprocess.run(
        ["fuser", str(accel)], capture_output=True, text=True, check=False
    )
    _PASSIVE_MONITORS = frozenset({"btop", "nvtop", "amdgpu_top", "radeontop", "htop", "top"})
    holders = []
    for p in fuser_r.stdout.split():
        ps = p.strip()
        if not (ps and ps.isdigit() and ps != my_pid):
            continue
        try:
            comm = Path(f"/proc/{ps}/comm").read_text().strip()
        except OSError:
            comm = ""
        if comm in _PASSIVE_MONITORS:
            continue
        holders.append(ps)
    if holders:
        return False, f"/dev/accel/accel0 held by PIDs: {','.join(holders)}"

    # Also avoid racing sibling NPU surveys (e.g. #879 npuvk cts_mustpass_survey / deqp-vk)
    # that briefly release /dev/accel/accel0 between chunks.
    proc = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, check=False)
    for line in proc.stdout.splitlines()[1:]:
        parts = line.strip().split(None, 1)
        if len(parts) < 2:
            continue
        pid_s, cmdline = parts[0], parts[1]
        if pid_s == my_pid:
            continue
        if any(k in cmdline for k in ("cts_mustpass_survey", "deqp-vk", "loom-test", "loom-benchmark")):
            if "pgrep" not in cmdline and "grep" not in cmdline:
                return False, f"sibling NPU job active (pid {pid_s}): {cmdline[:100]}"

    if require_gpu_idle:
        kfd = Path("/dev/kfd")
        if kfd.exists():
            kfd_r = subprocess.run(["fuser", "/dev/kfd"], capture_output=True, text=True, check=False)
            kfd_pids = [
                p.strip()
                for p in kfd_r.stdout.split()
                if p.strip() and p.strip().isdigit() and p.strip() != my_pid
            ]
            if kfd_pids:
                return False, f"/dev/kfd held by sibling GPU PIDs: {','.join(kfd_pids)}"
        sensors = read_gpu_sensors()
        if sensors["dpm_level"] not in ("auto", "unknown"):
            return False, f"DPM level is {sensors['dpm_level']!r}, must be 'auto'"
        if sensors["gpu_busy_percent"] > 0:
            return (
                False,
                f"gpu_busy_percent={sensors['gpu_busy_percent']}% (must be 0% for clean NPU run)",
            )
    return True, "ok"


def wait_for_npu_available(
    timeout_sec: float = 60.0,
    poll_sec: float = 1.0,
    require_gpu_idle: bool = True,
) -> Tuple[bool, str]:
    """Waits cleanly for /dev/accel/accel0 (and optionally gpu_busy==0%) without busy-spinning."""
    import time

    deadline = time.monotonic() + max(0.0, float(timeout_sec))
    ok, reason = check_npu_available(require_gpu_idle=require_gpu_idle)
    while not ok and time.monotonic() < deadline:
        time.sleep(min(poll_sec, max(0.05, deadline - time.monotonic())))
        ok, reason = check_npu_available(require_gpu_idle=require_gpu_idle)
    return ok, reason
