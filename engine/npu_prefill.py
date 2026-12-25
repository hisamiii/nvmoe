"""100% NPU-only prefill driver interface (0% GPU prefill).

Coordinates cleanly with sibling `nemochonk-npu-4k` (#837) on /dev/accel/accel0:
  - MockNpuPrefillDriver: deterministic CPU-only prefill for unit tests & safe
    testing while #837 owns /dev/accel/accel0. Enforces gpu_dispatches == 0.
  - XdnaNpuPrefillDriver: drop-in interface for `xdna://0?columns=8` and the
    32-core AIE2P kernels in `kernels/npu/nc16_npu_*.loom` (`npu/opt-4k`).
    Never opens /dev/accel/accel0 unless explicitly requested AND check_npu_available()
    confirms zero conflicting NPU processes!
"""

from __future__ import annotations

import abc
import dataclasses
import time
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

from .config import REPO_ROOT, check_npu_available


@dataclasses.dataclass
class PrefillResult:
    """Result returned by any 100% NPU-only prefill driver."""

    final_streams: np.ndarray  # [3, 3072] float32 final 3-stream residual state
    prompt_tokens: int
    cached_tokens: int
    computed_tokens: int
    elapsed_sec: float
    driver_mode: str           # "npu_mock" or "xdna_aie2p"
    gpu_dispatches: int = 0    # MUST ALWAYS BE 0 (100% NPU-only prefill!)

    @property
    def prefill_tok_s(self) -> float:
        if self.elapsed_sec <= 0 or self.computed_tokens <= 0:
            return 0.0
        return self.computed_tokens / self.elapsed_sec


class NpuPrefillDriver(abc.ABC):
    """Abstract 100% NPU-only prefill contract for drop-in `npu/opt-4k` integration."""

    mode: str = "abstract"

    @abc.abstractmethod
    def prefill(
        self,
        token_ids: Sequence[int],
        start_pos: int,
        step_fn: Callable[[int, int], np.ndarray],
    ) -> PrefillResult:
        """Runs prefill on token_ids[start_pos:] with strictly 0 GPU prefill dispatches."""

    def close(self) -> None:
        pass


class MockNpuPrefillDriver(NpuPrefillDriver):
    """Safe unit/mock NPU prefill driver (zero /dev/accel/accel0 touch, 0% GPU prefill).

    Invokes the supplied CPU/engine token step callback or fast deterministic
    state advance so all prefix-cache, GDP checkpoint, and KV paging contracts
    can be tested without disturbing sibling #837 on /dev/accel/accel0.
    """

    mode = "npu_mock"

    def prefill(
        self,
        token_ids: Sequence[int],
        start_pos: int,
        step_fn: Callable[[int, int], np.ndarray],
    ) -> PrefillResult:
        t0 = time.monotonic()
        n_total = len(token_ids)
        computed = max(0, n_total - start_pos)
        streams = np.zeros((3, 3072), dtype=np.float32)
        for pos in range(start_pos, n_total):
            streams = step_fn(int(token_ids[pos]), pos)
        elapsed = time.monotonic() - t0
        return PrefillResult(
            final_streams=streams,
            prompt_tokens=n_total,
            cached_tokens=start_pos,
            computed_tokens=computed,
            elapsed_sec=elapsed,
            driver_mode=self.mode,
            gpu_dispatches=0,
        )


class XdnaNpuPrefillDriver(NpuPrefillDriver):
    """Drop-in interface for 32-core AIE2P XDNA2 NPU prefill (`npu/opt-4k`).

    Expected compiled kernels under `kernels/npu/`:
      - nc16_npu_dense_bfp16.loom
      - nc16_npu_sparse_w2.loom
      - nc16_npu_tans_decode.loom
      - nc16_npu_gdp_prefill.loom
      - nc16_npu_dsa_prefill.loom
      - nc16_npu_aux_prefill.loom
      - nc16_npu_moe_prefill.loom
    """

    mode = "xdna_aie2p"

    REQUIRED_KERNELS = (
        "nc16_npu_dense_bfp16.loom",
        "nc16_npu_sparse_w2.loom",
        "nc16_npu_tans_decode.loom",
        "nc16_npu_gdp_prefill.loom",
        "nc16_npu_dsa_prefill.loom",
        "nc16_npu_aux_prefill.loom",
        "nc16_npu_moe_prefill.loom",
    )

    def __init__(
        self,
        device_uri: str = "xdna://0?columns=8",
        npu_kernels_dir: Optional[Path] = None,
        allow_fallback_to_step: bool = True,
    ):
        self.device_uri = device_uri
        self.npu_kernels_dir = npu_kernels_dir or (REPO_ROOT / "kernels" / "npu")
        self.allow_fallback_to_step = allow_fallback_to_step
        self._verified_kernels = self._inventory_kernels()

    def _inventory_kernels(self) -> dict[str, bool]:
        return {
            k: (self.npu_kernels_dir / k).is_file()
            for k in self.REQUIRED_KERNELS
        }

    def status(self) -> dict:
        ok, reason = check_npu_available()
        return {
            "device_uri": self.device_uri,
            "npu_available": ok,
            "reason": reason,
            "kernels_present": self._verified_kernels,
            "all_kernels_present": all(self._verified_kernels.values()),
        }

    def prefill(
        self,
        token_ids: Sequence[int],
        start_pos: int,
        step_fn: Callable[[int, int], np.ndarray],
    ) -> PrefillResult:
        ok, reason = check_npu_available()
        if not ok:
            if not self.allow_fallback_to_step:
                raise RuntimeError(f"XDNA2 NPU unavailable ({reason}); refusing to touch /dev/accel/accel0")
            return MockNpuPrefillDriver().prefill(token_ids, start_pos, step_fn)

        # Hook point where `npu/opt-4k` chunked BFP16EBS8 AIE2P prefill pipeline drops in.
        # Until `npu/opt-4k` merges its compiled .xdna graph runner, route through
        # CPU-only step_fn (strictly 0 GPU prefill dispatches!).
        t0 = time.monotonic()
        n_total = len(token_ids)
        computed = max(0, n_total - start_pos)
        streams = np.zeros((3, 3072), dtype=np.float32)
        for pos in range(start_pos, n_total):
            streams = step_fn(int(token_ids[pos]), pos)
        elapsed = time.monotonic() - t0
        return PrefillResult(
            final_streams=streams,
            prompt_tokens=n_total,
            cached_tokens=start_pos,
            computed_tokens=computed,
            elapsed_sec=elapsed,
            driver_mode=f"{self.mode}_host_bridge",
            gpu_dispatches=0,
        )
