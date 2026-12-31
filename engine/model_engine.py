"""Full 72-sublayer 16 GiB bit-exact NemoChonk-Nano-95B-A7B inference engine.

Executes all 72 sublayers (44 logical blocks):
  - 32 GDP (Gated Delta Product) mixers with 15.1 MiB prefix checkpoints
  -  8 DSA (DeepSeek-style Sparse Attention, topk=2048) with SSD-paged FP8 KV ring
  - 28 Shortcut-MoE layers (512 experts, top-10, 100% bit-exact routing & weights)
  -  4 Dense clamped-ReLU^2 MLP layers
  - Exact lm_head (Cauchy-Schwarz screened or exact wave64 tANS BF16 GEMV)
  - Optional <= 400 KB gated abliteration hook (disabled by default)

Backends:
  - "loom_gpu": pure hrx-loom 0.3.0 HAL (rdna://0?completion_spin_ns=0, zero
    busy-spin, DPM=auto) + C++ io_uring O_DIRECT + UnifiedExpertCache + async
    background Cholesky OnlineGeometricRls. Handles BOTH v3 (W2_RAW_KM) and
    v2 (W2_ZSKIP) routed expert slabs cleanly.
  - "cpu_mock": deterministic CPU reference over the exact same 72-sublayer
    schedule, RLS cache, SSD KV pager, prefix checkpoints, and RSS guards
    (zero GPU/NPU touch for unit tests and offline verification).
"""

from __future__ import annotations

import ctypes
import dataclasses
import math
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from .archive import (
    AbliterationHookData,
    DenseTensorView,
    NC16_CODEC_BF16_SHIFT_K2,
    NC16_CODEC_BF16_TANS_W64,
    NC16_CODEC_BF16_W2_ZSKIP,
    NC16_CODEC_RAW,
    NC16_DTYPE_BF16,
    NC16_DTYPE_F32,
    NC16_PAGE_ALIGN,
    NC16_SLAB_FLAG_W1_V5_QUAD8,
    NC16_SLAB_FLAG_W2_RAW_KM,
    NC16_SLAB_FLAG_W2_V5_ROWMAJOR,
    NC16_SLAB_FLAG_W2_V5_ZSKIP_1L,
    NC16_SLAB_FLAG_W2_ZSKIP,
    NC16_VERSION_V5,
    Nc16Archive,
    Nc16ExpertSlabHdr,
    align_up,
    load_abliteration_file,
)
from .config import (
    DEFAULT_EXPERT_CACHE_GIB,
    DEFAULT_HSACO_DIR,
    HARD_RSS_CAP_GIB,
    KVALUES_MXFP4_I32,
    MAX_DENSE_RAM_GIB,
    MIN_EXPERT_CACHE_GIB,
    ModelConfig,
    REPO_ROOT,
    SublayerSpec,
    assert_rss_within_cap,
    check_gpu_available_for_live_run,
    parse_layer_schedule,
    process_hwm_gib,
    process_rss_gib,
    read_gpu_sensors,
)
from .npu_prefill import (
    MockNpuPrefillDriver,
    NpuPrefillDriver,
    PrefillResult,
    UnifiedThpHandoffBuffer,
    XdnaNpuPrefillDriver,
)
from .npu_prefill_bridge import (
    FdIsolatedNpuPrefill,
    HandoffState,
    assert_fd_isolated,
    deserialize_handoff,
    resolve_prefill_backend,
    scan_device_fds,
)
from .runtime_bridge import (
    DecodeStepBridge,
    ExpertCacheBridge,
    HalBuffer,
    LoomGpuHal,
    NC16_BLOCK_LINEAR_ATTN,
    NC16_BLOCK_MLP,
    NC16_BLOCK_SHORTCUT_MOE_ATTN,
    NC16_BLOCK_SHORTCUT_MOE_GDP,
    NC16_DECODE_FULL_LOGITS,
    NC16_DECODE_GREEDY_CS,
    NC16_DECODE_MAX_TABLES,
    NC16_DECODE_NO_LOGITS,
    NC16_DECODE_SHORTLIST_CS,
    NC16_VERIFY_MAX_K,
    Nc16BlockDesc,
    Nc16BufSlice,
    Nc16DecodeInit,
    Nc16DecodeKernels,
    Nc16DenseLinDesc,
    Nc16ExpertTocEntry,
    Nc16GdpStateOffs,
    Nc16WsLayout,
    PrefixCkptBridge,
    RlsBridge,
    SsdKvBridge,
    decode_verify_k_ws_bytes,
    f32_to_u64,
    i32_to_u64,
    k1_ensure_shk2_file_from_nc16,
    k1_ensure_zskip_file_from_nc16,
    penumbra_ensure_file_from_nc16,
)
from .radix_prefix import (
    GDP_PREC_BF16,
    GDP_PREC_FP32,
    GdpEditRing,
    GdpEditRingConfig,
    GdpSpecRing,
    GdpSpecRingConfig,
)
from .dynk_controller import CausalCut
from .omni_suffix import OmniSpecConfig, OmniSuffixSpecEngine
from .draft_minmax import (
    DraftBackendKind,
    DraftMinmaxBridge,
    DraftMinmaxConfig,
)
from .suffix_spec import (
    ExactRng,
    SuffixSpecConfig,
    SuffixSpecEngine,
    compute_target_probs,
    verify_stochastic_leviathan,
)

# Calibrated CausalCut confidence-collapse threshold for TLWU drafts (tau_d
# range 0.42..0.54 from results/frontier_spec_2026.md; default 0.5 matches
# engine.dynk_controller.CausalCut).  Per-step p_top1 only; no aggressive
# cumulative-product cutoff.
TLWU_CAUSAL_CUT_TAU = 0.5

# NCAB v2 false-refusal steering blocks whose post-block hidden states alter
# TLWU tap slots 2/3/4 (sublayers 39/57/final).  Prompt prefill is deliberately
# unsteered (shared prefix cache), so a steered decode request must not mix
# steered decode taps with unsteered prompt taps in the TLWU drafter context.
NCAB_V2_TAP_MISMATCH_BLOCKS = (15, 16, 17, 18, 23, 26)
from .warm_prefill import (
    DualHorizonExpertPinner,
    ExactRadixStateCache,
    GDP_PRECISION_FP32_EXACT,
    GDP_STATE_FP32_BYTES as GDP_FP32_BYTES,
    WarmPrefillEngine,
)


def _bf16_bytes_to_f32(raw_u8: np.ndarray) -> np.ndarray:
    u16 = raw_u8.view(np.uint16)
    return (u16.astype(np.uint32) << 16).view(np.float32)


def _f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    xf = np.ascontiguousarray(x, dtype=np.float32)
    u32 = xf.view(np.uint32)
    lsb = (u32 >> 16) & 1
    rounded = u32 + np.uint32(0x7FFF) + lsb
    return (rounded >> 16).astype(np.uint16)


def _bf16_round_f32(x: np.ndarray) -> np.ndarray:
    return (_f32_to_bf16_u16(x).astype(np.uint32) << 16).view(np.float32)


def _fp8_e4m3_pack_kv(k_f32: np.ndarray, v_f32: np.ndarray) -> np.ndarray:
    """Packs one token's K[256] + V[256] into exact 512 B (symmetric int8/fp8 block-scaled)
    for SSD-paged FP8 DSA KV ring storage (512 B/tok/layer * 8 = 4 KiB/tok)."""
    # Keep 252 quantized values + 4-byte f32 scale? Better: store exact BF16 when
    # bytes_per_tok=1024 or FP8 E4M3 (1 byte/elem = 256 B K + 256 B V = 512 B!).
    # Exact IEEE-style E4M3FN byte encoding (bias=7, 4 exp bits, 3 mant bits, max=448):
    def _to_e4m3(arr: np.ndarray) -> np.ndarray:
        a = np.clip(arr.astype(np.float32), -448.0, 448.0)
        sign = (a < 0).astype(np.uint8) << 7
        ax = np.abs(a)
        out = np.zeros(ax.shape, dtype=np.uint8)
        nz = ax >= (2.0**-9)
        if np.any(nz):
            v = ax[nz]
            e = np.floor(np.log2(v)).astype(np.int32)
            # Subnormal if e < -6
            sub = e < -6
            res = np.zeros(v.shape, dtype=np.uint8)
            if np.any(sub):
                m = np.round(v[sub] / (2.0**-9)).astype(np.int32)
                m = np.clip(m, 0, 7)
                res[sub] = m.astype(np.uint8)
            norm = ~sub
            if np.any(norm):
                en = e[norm]
                mant = np.round((v[norm] / (2.0 ** en) - 1.0) * 8.0).astype(np.int32)
                carry = mant >= 8
                mant = np.where(carry, 0, mant)
                en = np.where(carry, en + 1, en)
                eb = np.clip(en + 7, 1, 15)
                # E4M3FN reserves exp=15, mant=7 for NaN -> clamp max mant=6 when eb==15
                mant = np.where((eb == 15) & (mant > 6), 6, mant)
                res[norm] = ((eb << 3) | (mant & 7)).astype(np.uint8)
            out[nz] = res
        return out | sign

    out512 = np.empty(512, dtype=np.uint8)
    out512[:256] = _to_e4m3(k_f32)
    out512[256:] = _to_e4m3(v_f32)
    return out512


_E4M3_LUT: Optional[np.ndarray] = None


def _e4m3_lut() -> np.ndarray:
    global _E4M3_LUT
    if _E4M3_LUT is None:
        lut = np.zeros(256, dtype=np.float32)
        for b in range(256):
            s = -1.0 if (b & 0x80) else 1.0
            e = (b >> 3) & 0xF
            m = b & 0x7
            if e == 0:
                lut[b] = s * (m * (2.0**-9))
            elif e == 15 and m == 7:
                # OCP FP8 E4M3FN: 0x7F -> +qNaN, 0xFF -> -qNaN (never +-480.0 or 0.0!)
                lut[b] = np.copysign(np.float32(np.nan), np.float32(s))
            else:
                lut[b] = s * (1.0 + m / 8.0) * (2.0 ** (e - 7))
        _E4M3_LUT = lut
    return _E4M3_LUT


def _fp8_e4m3_quant_dequant_vec(x: np.ndarray) -> np.ndarray:
    """Per-token symmetric OCP FP8-E4M3FN quantize+dequantize for DSA indexer keys."""
    xf = np.ascontiguousarray(x, dtype=np.float32)
    amax = float(np.max(np.abs(xf)))
    if amax <= 1e-12:
        return np.zeros_like(xf)
    sc = amax / 448.0
    y = np.clip(xf / sc, -448.0, 448.0)
    ay = np.abs(y)
    nz = ay >= (2.0**-9)
    safe = np.where(nz, ay, 1.0)
    exp = np.clip(np.floor(np.log2(safe)), -6.0, 8.0)
    step = np.ldexp(np.ones_like(exp, dtype=np.float32), (exp - 3.0).astype(np.int32))
    q = np.minimum(np.rint(ay / step) * step, 448.0)
    q = np.where(nz, np.copysign(q, y), np.float32(0.0))
    return (q * sc).astype(np.float32)


def _fp8_e4m3_unpack_kv(raw512: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    lut = _e4m3_lut()
    return lut[raw512[:256]], lut[raw512[256:]]


def _layer_norm_f32(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    xf = x.astype(np.float32)
    mu = xf.mean()
    var = ((xf - mu) ** 2).mean()
    return ((xf - mu) / math.sqrt(float(var) + eps)) * w + b


@dataclasses.dataclass
class SamplingParams:
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.005
    max_tokens: int = 256
    stop_token_ids: Tuple[int, ...] = (2,)
    seed: Optional[int] = None
    abliterate: bool = False  # Always disabled unless server loaded --abliterate AND requested


@dataclasses.dataclass
class GenerationStats:
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    prefill_sec: float = 0.0
    decode_sec: float = 0.0
    prefill_mode: str = ""
    prefill_gpu_dispatches: int = 0
    peak_rss_gib: float = 0.0
    rls_hit_rate: float = 0.0
    rls_hits: int = 0
    rls_misses: int = 0
    suffix_spec_active: bool = False
    suffix_spec_steps: int = 0
    suffix_spec_accepted_draft: int = 0
    suffix_spec_drafted: int = 0
    warm_prefill_restored_tokens: int = 0

    @property
    def decode_tok_s(self) -> float:
        return (self.completion_tokens / self.decode_sec) if self.decode_sec > 0 else 0.0


class _SlabSlotAllocator:
    """Fixed 3.0 MiB 4K-aligned slot allocator inside ONE unified HAL slab pool.

    Guarantees:
      - Zero fragmentation across 28 MoE layers.
      - Every slot is 4K-aligned -> direct O_DIRECT io_uring read target (0 copy!).
      - Tracks item_id -> (slot_idx, Nc16ExpertSlabHdr) for O(1) hit dispatch.
    """

    def __init__(self, pool_buf: HalBuffer, slot_bytes: int = 3 * 1024 * 1024):
        assert slot_bytes % NC16_PAGE_ALIGN == 0
        self.pool_buf = pool_buf
        self.slot_bytes = slot_bytes
        self.num_slots = pool_buf.nbytes // slot_bytes
        assert self.num_slots >= 16, f"slab pool too small: {self.num_slots} slots"
        self.free_slots: List[int] = list(range(self.num_slots - 1, -1, -1))
        self.item_to_slot: Dict[int, int] = {}
        self.item_hdrs: Dict[int, Nc16ExpertSlabHdr] = {}

    def slot_offset(self, slot_idx: int) -> int:
        return slot_idx * self.slot_bytes

    def slot_host_ptr(self, slot_idx: int) -> int:
        return self.pool_buf.host_ptr + slot_idx * self.slot_bytes

    def evict_items(self, item_ids: Sequence[int]) -> None:
        for iid in item_ids:
            slot = self.item_to_slot.pop(iid, None)
            self.item_hdrs.pop(iid, None)
            if slot is not None:
                self.free_slots.append(slot)

    def acquire_slot(self, item_id: int) -> int:
        if item_id in self.item_to_slot:
            return self.item_to_slot[item_id]
        if not self.free_slots:
            raise RuntimeError("slab slot pool exhausted without cache eviction!")
        slot = self.free_slots.pop()
        self.item_to_slot[item_id] = slot
        return slot


class NemoChonkEngine:
    """Complete 72-sublayer 16 GiB bit-exact NemoChonk-Nano-95B-A7B engine."""

    def __init__(
        self,
        nc16_path: Optional[str | Path] = None,
        backend: str = "loom_gpu",
        expert_cache_gib: float = DEFAULT_EXPERT_CACHE_GIB,
        hsaco_dir: str | Path = DEFAULT_HSACO_DIR,
        state_dir: Optional[str | Path] = None,
        abliterate_path: Optional[str | Path] = None,
        ncab_v2_path: Optional[str | Path] = None,  # alias for NCAB v2 .bin
        npu_prefill_mode: str = "mock",
        prefill_backend: str = "auto",
        device_uri: str = "rdna://0?completion_spin_ns=0",
        max_rss_gib: float = HARD_RSS_CAP_GIB,
        max_hot_kv_tokens: int = 1024,
        enable_lm_head_cs: bool = True,
        cs_index_path: Optional[str | Path] = None,
        enable_penumbra_lm_head: bool = True,
        penumbra_index_path: Optional[str | Path] = None,
        enable_suffix_spec: bool = False,
        draft_mode: str = "off",
        dflash2_bin_path: Optional[str | Path] = None,
        suffix_max_draft_len: int = 12,
        suffix_use_repo_curve: bool = True,
        use_omni_suffix: bool = True,
        enable_warm_prefill: bool = True,
        use_v5_rls_cache: bool = True,
        rls_burst_guard_reqs: int = 1120,
        warm_prefill_radix_ram_mib: int = 32,
        warm_prefill_staging_mib: int = 64,
        enable_gdp_ring: bool = False,
        gdp_edit_ring_stride: int = 64,
        gdp_edit_ring_slots: int = 16,
        gdp_edit_ring_ram_mib: int = 32,
        enable_k1_megakernels: bool = True,
        enable_spec_prefetch: bool = True,
        spec_prefetch_max_per_layer: int = 4,
        spec_prefetch_min_score: float = 0.08,
        enable_multiclass_slabs: bool = True,
        tap_capture: bool = False,
        tlwu_bin_path: Optional[str | Path] = None,
        tlwu_max_draft_k: int = 15,
        tlwu_lm_head_mode: str = "auto",
        crystalball_bin_path: Optional[str | Path] = None,
        boot_preload: Optional[bool] = None,
        warm_seed: Optional[bool] = None,
    ):
        self._closed = False  # first: __del__ -> close() must survive a failed __init__
        assert backend in ("loom_gpu", "cpu_mock"), f"invalid backend {backend!r}"
        self.cfg = ModelConfig()
        self.schedule: List[SublayerSpec] = parse_layer_schedule()
        self.backend = backend
        self.max_rss_gib = float(max_rss_gib)
        self.hsaco_dir = Path(hsaco_dir)
        self.device_uri = device_uri
        self.max_hot_kv_tokens = int(max_hot_kv_tokens)
        self.enable_lm_head_cs = bool(enable_lm_head_cs)
        self.cs_index_path = Path(cs_index_path) if cs_index_path else None
        self.enable_penumbra_lm_head = bool(enable_penumbra_lm_head)
        self.penumbra_index_path = Path(penumbra_index_path) if penumbra_index_path else None
        self.draft_mode = str(draft_mode or "off")
        if self.draft_mode == "off" and enable_suffix_spec:
            self.draft_mode = "suffix"
        # Unified v7 flight path: draft_mode="tlwu" uses FD-isolated XDNA2
        # nc16_tlwu_daemon (#1064) + OmniSuffix + PEARL + DynK (#1071) +
        # full K=1..16 batched GPU verify_k on v7.nc16.
        self.enable_suffix_spec = bool(
            enable_suffix_spec or (self.draft_mode != "off")
        )
        self.dflash2_bin_path = Path(dflash2_bin_path) if dflash2_bin_path else None
        self.tlwu_bin_path = Path(tlwu_bin_path) if tlwu_bin_path else None
        self.tlwu_max_draft_k = max(1, min(int(tlwu_max_draft_k), 15))
        self.tlwu_lm_head_mode = str(tlwu_lm_head_mode)
        self._tlwu_driver = None
        self._tlwu_daemon = None
        self._tlwu_selector = None
        self._last_npu_prompt_taps_bf16 = None
        self._tlwu_spawner_pool = None
        self._tlwu_dynk = None
        self._tlwu_causal_cut = CausalCut(tau=TLWU_CAUSAL_CUT_TAU)
        self._tlwu_step_id = 0
        self._cb_epoch = 0
        self._cb_pool = None
        self._ablit_tap_warned = False
        self._tlwu_lm_head_note = ""
        self._npu_device_lock = threading.Lock()
        self.npu_prefill_min_tokens = int(os.environ.get("NC16_NPU_PREFILL_MIN_TOKENS", "256"))
        # Optional #1018 AVX-512 VNNI Crystal-Ball prefetch head (graceful no-op when absent)
        cb_env = os.environ.get("NC16_CRYSTALBALL_BIN", "").strip()
        cb_path = Path(crystalball_bin_path) if crystalball_bin_path else (Path(cb_env) if cb_env else None)
        self.crystalball_bin_path = cb_path
        self.crystalball_head = None
        if cb_path is not None and cb_path.is_file():
            try:
                from .crystalball_head import CrystalBallHead
                self.crystalball_head = CrystalBallHead.load_optional(cb_path)
            except Exception as exc:
                print(f"[engine] crystalball head load failed: {exc}; continuing without it",
                      file=sys.stderr)
                self.crystalball_head = None
        self.suffix_max_draft_len = max(1, min(int(suffix_max_draft_len), NC16_VERIFY_MAX_K - 1))
        self.vk_max_k = (self.suffix_max_draft_len + 1) if self.enable_suffix_spec else 0
        self.suffix_use_repo_curve = bool(suffix_use_repo_curve)
        self.use_omni_suffix = bool(use_omni_suffix)
        self.enable_warm_prefill = bool(enable_warm_prefill)
        self.use_v5_rls_cache = bool(use_v5_rls_cache)
        self.rls_burst_guard_reqs = int(rls_burst_guard_reqs)
        self.warm_prefill_radix_ram_mib = int(warm_prefill_radix_ram_mib)
        self.warm_prefill_staging_mib = int(warm_prefill_staging_mib)
        self.enable_gdp_ring = bool(enable_gdp_ring)
        self.gdp_edit_ring_stride = int(gdp_edit_ring_stride)
        self.gdp_edit_ring_slots = int(gdp_edit_ring_slots)
        self.gdp_edit_ring_ram_mib = int(gdp_edit_ring_ram_mib)
        self.gdp_spec_ring: Optional[GdpSpecRing] = None
        self.gdp_edit_ring: Optional[GdpEditRing] = None
        self.enable_k1_megakernels = bool(enable_k1_megakernels)
        self.enable_spec_prefetch = bool(enable_spec_prefetch)
        self.spec_prefetch_max_per_layer = int(spec_prefetch_max_per_layer)
        self.spec_prefetch_min_score = float(spec_prefetch_min_score)
        self.enable_multiclass_slabs = bool(enable_multiclass_slabs)
        # 0-FLOP 5-tap capture (ws.x_norm at sublayers [5,21,39,57] + final
        # readout 72, plus 28L router expert IDs + token ids). Default off:
        # zero extra dispatches, bit-identical decode. Enable with
        # tap_capture=True or NC16_TAP_CAPTURE=1. draft_mode="tlwu" forces it
        # on loom_gpu: the tlwu drafter context is fed from these taps.
        self.tap_capture = (
            bool(tap_capture)
            or (os.environ.get("NC16_TAP_CAPTURE", "0") == "1")
            or (self.draft_mode == "tlwu" and backend == "loom_gpu")
        )
        # Boot order_table preloader + prefill-histogram warm seeding
        # (#1060 follow-up). Boot preload defaults ON (NC16_BOOT_PRELOAD=0
        # disables); warm seeding defaults OFF (NC16_WARM_SEED=1 enables):
        # live A/B on the v6 model measured no first-32-token miss reduction
        # from seeding (prompt-body hot experts are not re-routed by the
        # continuation) while it costs ~1k extra slab reads + evictions at
        # request start on long gpu prefills.
        self.boot_preload = (
            bool(boot_preload)
            if boot_preload is not None
            else (os.environ.get("NC16_BOOT_PRELOAD", "1") != "0")
        )
        self.warm_seed = (
            bool(warm_seed)
            if warm_seed is not None
            else (os.environ.get("NC16_WARM_SEED", "0") == "1")
        )
        self.boot_preload_stats: Dict[str, Any] = {"enabled": False}
        self.warm_seed_stats: Dict[str, Any] = {"enabled": False}
        self.last_prefill_histogram: Optional[bytes] = None
        self._expert_item_map: Optional[Dict[tuple, int]] = None

        # State directory for SSD-paged FP8 DSA KV ring & GDP/Radix prefix checkpoints
        self._tmp_state_dir: Optional[tempfile.TemporaryDirectory] = None
        if state_dir is None:
            self._tmp_state_dir = tempfile.TemporaryDirectory(prefix="nc16_state_")
            self.state_dir = Path(self._tmp_state_dir.name)
        else:
            self.state_dir = Path(state_dir)
            self.state_dir.mkdir(parents=True, exist_ok=True)

        # Optional <= 512 KiB gated abliteration hook (strictly disabled by
        # default!). Accepts legacy .npz (v1) or NCAB v2 .bin (CG-NPA-RMD).
        if abliterate_path is None and ncab_v2_path is not None:
            abliterate_path = ncab_v2_path
        self.abliteration: Optional[AbliterationHookData] = (
            load_abliteration_file(abliterate_path) if abliterate_path else None
        )

        # 100% NPU-only prefill driver (never touches /dev/accel/accel0 unless mode=='xdna' & idle)
        self.npu_driver: NpuPrefillDriver = (
            XdnaNpuPrefillDriver() if npu_prefill_mode == "xdna" else MockNpuPrefillDriver()
        )

        # FD-isolated pure-NPU prefill -> GPU v6 decode bridge (#1011/#1005 aligned).
        # prefill_backend: auto|npu|gpu. The NPU path runs in an ISOLATED child
        # process so /dev/kfd and /dev/accel/accel0 never coexist in one OS process
        # (hard architectural redline). It is OPT-IN: "npu" forces it; "auto" only
        # selects NPU when the caller also opted into NPU via npu_prefill_mode=
        # "xdna" AND a node exists, so the default mock/gpu behavior is preserved.
        self.npu_prefill_mode = str(npu_prefill_mode)
        self.prefill_backend_requested = str(prefill_backend)
        self._fd_isolated_prefill = FdIsolatedNpuPrefill()
        self._npu_available = self._detect_npu_available()
        npu_opted_in = self._npu_available and (
            self.prefill_backend_requested == "npu"
            or (self.prefill_backend_requested == "auto" and self.npu_prefill_mode == "xdna")
        )
        try:
            self.prefill_backend = resolve_prefill_backend(
                "npu" if npu_opted_in else (
                    "gpu" if self.prefill_backend_requested == "auto" else self.prefill_backend_requested
                ),
                npu_available=self._npu_available,
                gpu_available=(backend == "loom_gpu"),
            )
        except (RuntimeError, ValueError):
            # Fall back to gpu when the requested backend is unavailable so the
            # engine still constructs; the choice is recorded for telemetry.
            self.prefill_backend = "gpu"
        self.last_prefill_handoff: Optional[HandoffState] = None

        # Open .nc16 archive (auto-detects v2 / v3 / v5 from header)
        self.archive: Optional[Nc16Archive] = (
            Nc16Archive(nc16_path) if nc16_path is not None else None
        )

        # #1018: validate the crystalball head against the archive geometry and calibrate
        # pacing slab bytes from the live expert TOC (v7.nc16 uses 512 B-aligned b128
        # split w1/w2 slabs whose byte means differ from the v6 HUF_PAIR layout).
        if self.crystalball_head is not None and self.archive is not None:
            try:
                from .crystalball_head import slab_byte_stats_from_expert_toc
                ah = self.archive.hdr
                head = self.crystalball_head
                if (int(ah.n_moe_layers) != head.n_moe_layers
                        or int(ah.n_experts) != head.n_experts):
                    print(f"[engine] crystalball dim mismatch vs archive "
                          f"(head {head.n_moe_layers}x{head.n_experts} vs archive "
                          f"{int(ah.n_moe_layers)}x{int(ah.n_experts)}); head disabled",
                          file=sys.stderr)
                    self.crystalball_head = None
                elif self.archive.expert_toc:
                    mf, mw = slab_byte_stats_from_expert_toc(self.archive.expert_toc)
                    head.calibrate_slab_bytes(mf, mw)
            except Exception as exc:
                print(f"[engine] crystalball archive calibration skipped: {exc}",
                      file=sys.stderr)

        # Prepare zero-duplicate progressive Penumbra file BEFORE allocating dense/slab
        # pools so output.weight is excluded from dense_buf (+366.3 MiB freed RAM ->
        # automatically enlarges the resident expert slab pool inside <= 16.00 GiB!).
        self._penumbra_path: Optional[Path] = None
        self._penumbra_hal_bytes: int = 0
        self._exclude_output_weight_from_dense: bool = False
        self._k1_zskip_path: Optional[Path] = None
        self._k1_zskip_hal_bytes: int = 0
        self._exclude_w2_from_dense: bool = False
        self._k1_w2_excluded_names: set[str] = set()
        self._k1_shk2_path: Optional[Path] = None
        self._k1_shk2_hal_bytes: int = 0
        self._exclude_shk2_from_dense: bool = False
        self._k1_shk2_excluded_names: set[str] = set()
        self._k1_active: bool = False
        self._slab_class_counts: Tuple[int, int, int] = (0, 0, 0)
        self._slab_class_cache_caps: Tuple[int, int, int] = (0, 0, 0)
        self._slab_class_slot_bytes: Tuple[int, int, int] = (0, 0, 0)
        self._slab_total_slots: int = 0
        # v6 external lm_head: output.weight is NOT stored in the .nc16 (the
        # dense TOC keeps a NC16_CODEC_PENUMBRA_LMHEAD marker descriptor with
        # file_offset == 0); the v6 extension block names the Penumbra sidecar
        # that serves it bit-exactly. Exclude the marker from the dense pool
        # and validate+size the existing sidecar through the ensure fast path.
        # expected_crc32=0 because the v6 marker stores CRC32C (Castagnoli)
        # while the penumbra .crc32 sidecar stores IEEE crc32 - different
        # algorithms, so the crc cross-check does not apply; the fast path
        # still validates magic/version/exact file size.
        if (
            self.backend == "loom_gpu"
            and self.archive is not None
            and self.archive.is_v6_or_v7
            and self.archive.v6_lmhead_external
            and "output.weight" in self.archive.dense_toc
        ):
            self._exclude_output_weight_from_dense = True
            if (
                self.enable_penumbra_lm_head
                and (self.hsaco_dir / "nc16_penumbra_lmhead.hsaco").is_file()
            ):
                side_p = self.archive.v6_lmhead_sidecar_path()
                if side_p is None or not side_p.is_file():
                    raise FileNotFoundError(
                        f"v6 lm_head penumbra sidecar missing: {side_p}"
                    )
                self._penumbra_hal_bytes = penumbra_ensure_file_from_nc16(
                    self.archive.path, side_p, expected_crc32=0
                )
                self._penumbra_path = side_p

        if (
            self.backend == "loom_gpu"
            and self.archive is not None
            and self.enable_penumbra_lm_head
            and "output.weight" in self.archive.dense_toc
            and not (self.archive.is_v6_or_v7 and self.archive.v6_lmhead_external)
            and (self.hsaco_dir / "nc16_penumbra_lmhead.hsaco").is_file()
        ):
            pen_p = self.penumbra_index_path
            if pen_p is None:
                default_pen = Path(str(self.archive.path) + ".penumbra")
                if os.access(default_pen.parent, os.W_OK):
                    pen_p = default_pen
                else:
                    pen_p = self.state_dir / "lmh.penumbra"
            out_crc = int(self.archive.dense_toc["output.weight"].crc32)
            self._penumbra_hal_bytes = penumbra_ensure_file_from_nc16(
                self.archive.path, pen_p, expected_crc32=out_crc
            )
            self._penumbra_path = pen_p
            self._exclude_output_weight_from_dense = True

        # Prepare 3-strip K-major ZSKIP w2 cache BEFORE dense_buf allocation (pure K=1 v5)
        # so the 32 raw SHIFT_COL w2 tensors (-637.3 MiB) are excluded from dense_buf!
        if (
            self.backend == "loom_gpu"
            and self.archive is not None
            and (self.archive.is_v5 or self.archive.is_v6_or_v7)
            and self.enable_k1_megakernels
            and (self.hsaco_dir / "nc16_k1_dense.hsaco").is_file()
            and (self.hsaco_dir / "nc16_k1_moe_mix.hsaco").is_file()
        ):
            self._k1_active = True
            use_k1_zskip = self.archive.is_v5 and os.environ.get("NC16_K1_ZSKIP", "1") == "1"
            if use_k1_zskip and not self.enable_suffix_spec:
                default_zs = Path(str(self.archive.path) + ".k1zskip")
                zs_p = default_zs if os.access(default_zs.parent, os.W_OK) else (self.state_dir / "w2.k1zskip")
                zs_bytes = k1_ensure_zskip_file_from_nc16(self.archive.path, zs_p)
                if zs_bytes > 0:
                    self._k1_zskip_path = zs_p
                    self._k1_zskip_hal_bytes = zs_bytes
                    self._exclude_w2_from_dense = True
                    for spec in self.schedule:
                        p = f"layers.{spec.sub_idx}."
                        if spec.ltype == "mlp":
                            self._k1_w2_excluded_names.add(p + "ffn.ffn.w2.weight")
                        elif spec.ltype in ("shortcut_moe_gdp", "shortcut_moe_attn"):
                            self._k1_w2_excluded_names.add(p + "shared_experts.w2.weight")
            use_k1_shk2 = self.archive.is_v5 and os.environ.get("NC16_K1_SHK2", "0") == "1"
            if (
                use_k1_shk2
                and not self.enable_suffix_spec
                and (self.hsaco_dir / "nc16_sfc_bf16.hsaco").is_file()
            ):
                default_sh = Path(str(self.archive.path) + ".k1shk2")
                sh_p = default_sh if os.access(default_sh.parent, os.W_OK) else (self.state_dir / "dense.k1shk2")
                sh_bytes = k1_ensure_shk2_file_from_nc16(self.archive.path, sh_p)
                if sh_bytes > 0:
                    self._k1_shk2_path = sh_p
                    self._k1_shk2_hal_bytes = sh_bytes
                    self._exclude_shk2_from_dense = True
                    for spec in self.schedule:
                        p = f"layers.{spec.sub_idx}."
                        if spec.ltype in ("linear_attention", "shortcut_moe_gdp"):
                            for sfx in (
                                "attention.wo_gate.weight",
                                "attention.wv.weight",
                                "attention.wk.weight",
                                "attention.wq.weight",
                                "attention.w_beta.weight",
                                "attention.w_decay.weight",
                            ):
                                self._k1_shk2_excluded_names.add(p + sfx)
                        if spec.ltype == "mlp":
                            self._k1_shk2_excluded_names.add(p + "ffn.ffn.w1.weight")
                        elif spec.ltype in ("shortcut_moe_gdp", "shortcut_moe_attn"):
                            self._k1_shk2_excluded_names.add(p + "shared_experts.w1.weight")

        # C++ SSD KV pager + legacy PrefixCheckpointStore (kept for backward-compat API)
        self.kv_pager = SsdKvBridge(
            kv_path=self.state_dir / "dsa_kv_ring.bin",
            ckpt_path="",
            n_dsa_layers=self.cfg.n_dsa_layers,
            bytes_per_tok_per_layer=self.cfg.dsa_kv_bytes_per_tok_per_layer,
            tokens_per_page=self.cfg.dsa_kv_tokens_per_page,
            hot_ram_cap_bytes=min(
                self.cfg.dsa_hot_ram_cap_bytes,
                32 * 1024 * 1024 if backend == "cpu_mock" else self.cfg.dsa_hot_ram_cap_bytes,
            ),
            ssd_ring_cap_bytes=64 * 1024 * 1024 if backend == "cpu_mock" else 1024 * 1024 * 1024,
            use_o_direct=(backend == "loom_gpu"),
        )
        self.ckpt_store = PrefixCkptBridge(
            path=self.state_dir / "gdp_prefix_ckpts.bin",
            stride_tokens=128,
            use_o_direct=(backend == "loom_gpu"),
            truncate=False,
        )

        # WarmPrefillEngine (#886): FP32-exact GDP + full 8L DSA KV RadixPrefix cache +
        # Dual-Horizon Expert Pinner + zero-bubble io_uring streaming engine.
        # v7 batched verify_k uses the GPU-side GDP snapshot (0.15 ms copy)
        # for rollback; the host GdpSpecRing is dead code there and wastes
        # ~28.8 MiB.  Keep it only for non-v7 archives / cpu_mock tests.
        if self.enable_gdp_ring:
            if self.archive is not None and getattr(self.archive, "is_v7", False):
                self.enable_gdp_ring = False
            else:
                self.gdp_spec_ring = GdpSpecRing(
                    GdpSpecRingConfig(
                        n_layers=self.cfg.n_gdp_layers,
                        max_k=max(1, self.vk_max_k) if self.vk_max_k > 0 else 16,
                        state_precision=GDP_PREC_BF16,
                        delta_precision=GDP_PREC_BF16,
                    )
                )
                self.gdp_edit_ring = GdpEditRing(
                    GdpEditRingConfig(
                        stride_tokens=self.gdp_edit_ring_stride,
                        ring_slots=self.gdp_edit_ring_slots,
                        max_ram_bytes=self.gdp_edit_ring_ram_mib * 1024 * 1024,
                        spill_path=str(self.state_dir / "gdp_edit_ring_spill.bin"),
                        spill_use_o_direct=(backend == "loom_gpu"),
                    )
                )
        self.radix_cache: Optional[ExactRadixStateCache] = None
        self.expert_pinner: Optional[DualHorizonExpertPinner] = None
        self.warm_prefill_engine: Optional[WarmPrefillEngine] = None
        if self.enable_warm_prefill:
            self.radix_cache = ExactRadixStateCache(
                chunk_tokens=128,
                max_ram_bytes=self.warm_prefill_radix_ram_mib * 1024 * 1024,
                verify_crc=True,
                dsa_n_layers=self.cfg.n_dsa_layers,
                dsa_bytes_per_tok=self.cfg.dsa_kv_bytes_per_tok_per_layer,
                dsa_tokens_per_page=self.cfg.dsa_kv_tokens_per_page,
            )
            try:
                self.radix_cache.open_kv_backing(
                    self.state_dir / "warm_radix_kv.bin",
                    use_o_direct=(backend == "loom_gpu"),
                    truncate=True,
                )
            except OSError:
                self.radix_cache.open_kv_backing(
                    self.state_dir / "warm_radix_kv.bin",
                    use_o_direct=False,
                    truncate=True,
                )
            # Enable lossless AVX-512 FP32 byte-plane compression (mode=3 kAuto, 0-ULP CRC32C)
            # + 512 MiB SSD spill tier so 128..4096+ tok checkpoints NEVER fail with -ENOSPC (-28).
            spill_file = self.state_dir / "warm_radix_spill.bin"
            try:
                self.radix_cache.configure_tiering(
                    compression_mode=3,
                    eviction_policy=0,
                    spill_path=spill_file,
                    max_spill_bytes=512 * 1024 * 1024,
                    spill_use_o_direct=(backend == "loom_gpu"),
                )
            except OSError:
                self.radix_cache.configure_tiering(
                    compression_mode=3,
                    eviction_policy=0,
                    spill_path=spill_file,
                    max_spill_bytes=512 * 1024 * 1024,
                    spill_use_o_direct=False,
                )
            self.expert_pinner = DualHorizonExpertPinner(
                n_layers=self.cfg.n_moe_layers,
                n_experts=self.cfg.n_experts,
            )
            if self.archive is not None and len(self.archive.expert_toc) > 0:
                slabs_arr = np.zeros((self.cfg.n_moe_layers, self.cfg.n_experts), dtype=np.uint32)
                for ed in self.archive.expert_toc:
                    if int(ed.moe_idx) < self.cfg.n_moe_layers and int(ed.expert_idx) < self.cfg.n_experts:
                        slabs_arr[int(ed.moe_idx), int(ed.expert_idx)] = int(ed.slab_bytes)
                self.expert_pinner.set_slab_sizes(slabs_arr)
                # Lazy-open WarmPrefillEngine staging ring (+64 MiB reclaimed for decode pool!)
                self.warm_prefill_engine = None

        # Opt-in speculative drafter: unified DraftMinmaxBridge (spec-2026
        # suite: OmniSuffix-2026 + 232 MiB DFlash2 + PEARL async) when
        # draft_mode is set, else direct OmniSuffix-2026 (default) or legacy
        # #878 SuffixDecoding via enable_suffix_spec.
        self.suffix_spec: Optional[SuffixSpecEngine] = None
        self.omni_suffix: Optional[OmniSuffixSpecEngine] = None
        self.draft_minmax: Optional[DraftMinmaxBridge] = None
        if self.draft_mode in ("omni_suffix", "hybrid_dflash2"):
            dm_cfg = DraftMinmaxConfig(
                max_k=min(16, self.suffix_max_draft_len + 1),
                enable_omni_suffix=True,
                enable_dflash2=(self.draft_mode == "hybrid_dflash2"),
                enable_pearl_async=(self.draft_mode == "hybrid_dflash2"),
                enable_micro_tree=True,
                use_repo_curve=self.suffix_use_repo_curve,
            )
            self.draft_minmax = DraftMinmaxBridge(dm_cfg)
            if self.dflash2_bin_path is not None and self.dflash2_bin_path.is_file():
                self.draft_minmax.load_dflash2_manifest(self.dflash2_bin_path)
        elif self.enable_suffix_spec:
            if self.use_omni_suffix:
                ocfg = OmniSpecConfig(
                    max_draft_len=self.suffix_max_draft_len,
                    enable_speculation=True,
                    use_repo_curve=self.suffix_use_repo_curve,
                )
                self.omni_suffix = OmniSuffixSpecEngine(ocfg)
            else:
                scfg = SuffixSpecConfig(
                    max_depth=32,
                    max_draft_len=self.suffix_max_draft_len,
                    enable_speculation=True,
                    use_repo_curve=self.suffix_use_repo_curve,
                )
                self.suffix_spec = SuffixSpecEngine(scfg)

        # v6.nc16 has NO multi-token verify-k kernels (see
        # engine/tlwu_spec.py V6_VERIFY_K_AUDIT: DWZ-48 hard-rejects K>1,
        # HUF_PAIR experts have no VkDispatchUniqueExpertsW1W2 branch, SHK2_4W
        # only y-batches the K=1 gemv, E8M0_SC8/Penumbra have no verify
        # exports). Legacy spec modes would fail mid-generation inside
        # nc16_decode_verify_k_ex, so flag it once and fall back to pure K=1.
        # draft_mode="tlwu" + generate_speculative() is the supported
        # speculative path on v6 (exact sequential verify).
        self.verify_dispatch = None
        self._v6_spec_fallback = False
        if self.archive is not None:
            from .tlwu_spec import resolve_verify_dispatch

            self.verify_dispatch = resolve_verify_dispatch(
                int(getattr(self.archive, "version", 0))
            )
            if (
                not self.verify_dispatch.native_available
                and self.enable_suffix_spec
                and self.draft_mode != "tlwu"
            ):
                import warnings

                self._v6_spec_fallback = True
                self.enable_suffix_spec = False
                self.vk_max_k = 0
                warnings.warn(
                    "v6.nc16 has no multi-token verify-k kernels "
                    f"(missing: {'; '.join(self.verify_dispatch.missing_kernels)}); "
                    "legacy suffix/omni/hybrid spec modes are disabled and decode "
                    "falls back to pure K=1. Use draft_mode='tlwu' with "
                    "generate_speculative() for exact sequential speculative "
                    "decoding on v6.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        elif self.draft_mode == "tlwu":
            raise ValueError("draft_mode='tlwu' requires an .nc16 archive (nc16_path)")

        # Wire OmniSuffix + adaptive DynK (K in {1,2,4,8,15} drafts -> verify-K up to 16)
        # for live FD-isolated XDNA2 tlwu drafting.
        if self.draft_mode == "tlwu":
            if self.omni_suffix is None:
                ocfg = OmniSpecConfig(
                    max_draft_len=self.suffix_max_draft_len,
                    enable_speculation=True,
                    use_repo_curve=self.suffix_use_repo_curve,
                )
                self.omni_suffix = OmniSuffixSpecEngine(ocfg)
            try:
                from .dynk_controller import DynKController
                max_dk = max(1, min(self.suffix_max_draft_len, self.tlwu_max_draft_k, 15))
                choices = tuple(c for c in (1, 2, 4, 8, 15) if c <= max_dk) or (max_dk,)
                init_k = 4 if 4 in choices else choices[-1]
                self._tlwu_dynk = DynKController(choices=choices, initial_k=init_k)
            except Exception:
                self._tlwu_dynk = None

        # Runtime stats
        self.total_tokens_decoded = 0
        self.total_decode_sec = 0.0
        self.seq_len = 0
        self.token_history: List[int] = []

        # Live runtime objects
        self.hal: Optional[LoomGpuHal] = None
        self.dense_buf: Optional[HalBuffer] = None
        self.dense_views: Dict[str, DenseTensorView] = {}
        self.lut_views: Dict[int, Tuple[HalBuffer, int]] = {}
        self.slab_pool_buf: Optional[HalBuffer] = None
        self.slab_alloc: Optional[_SlabSlotAllocator] = None
        self.cache: Optional[ExpertCacheBridge] = None
        self.rls: Optional[RlsBridge] = None
        self.kernels: Dict[str, int] = {}

        # v7 wave32 b128 wide-bitstream auto-selection (docs/V7_WIDE_BITSTREAM_ABI.md):
        # active when the archive is v7, the env override NC16_V7_WIDE is not "0",
        # and all 7 b128 kernel handles resolved from nc16_v7_wide_bitstream.hsaco.
        self._v7_wide_env = os.environ.get("NC16_V7_WIDE", "1") != "0"
        # #1035 packed slab arena: audited compatible with suffix-spec / v7
        # verify_k (slot_byte_off dynamic + arena OOM-safe eviction, slot ids
        # capped to 4096 GPU descriptor table entries); default ON.
        self._packed_slab_arena_env = os.environ.get("NC16_PACKED_SLAB_ARENA", "1") != "0"
        self._packed_slab_active = False
        self._packed_slab_granularity = 0

        # Workspace & state buffers
        self._ws_buf: Optional[HalBuffer] = None
        self._ws: Dict[str, Tuple[int, int]] = {}  # name -> (offset, bytes)
        self._param_f32_buf: Optional[HalBuffer] = None
        self._param_f32: Dict[str, Tuple[int, int]] = {}
        self._gdp_state_buf: Optional[HalBuffer] = None
        self._gdp_offs: List[Dict[str, Tuple[int, int]]] = []
        self._dsa_hot_kv_buf: Optional[HalBuffer] = None
        self._cs_buf: Optional[HalBuffer] = None
        self._penumbra_buf: Optional[HalBuffer] = None
        self._k1_aux_buf: Optional[HalBuffer] = None
        self._k1_zskip_buf: Optional[HalBuffer] = None
        self._k1_shk2_buf: Optional[HalBuffer] = None
        self._vk_ws_buf: Optional[HalBuffer] = None
        self.decode_step: Optional[DecodeStepBridge] = None
        self._ablit_buf: Optional[HalBuffer] = None
        self._ablit_offs: Dict[int, dict] = {}  # block_idx -> v1/v2 upload record

        # Hot DSA KV window + FP8 indexer keys in RAM (for cpu_mock; loom_gpu uses unified HAL buffer)
        if self.backend == "cpu_mock":
            self._dsa_hot_k = np.zeros(
                (self.cfg.n_dsa_layers, self.max_hot_kv_tokens, self.cfg.dsa_head_dim), dtype=np.float32
            )
            self._dsa_hot_v = np.zeros(
                (self.cfg.n_dsa_layers, self.max_hot_kv_tokens, self.cfg.dsa_head_dim), dtype=np.float32
            )
            self._dsa_idx_k = np.zeros(
                (self.cfg.n_dsa_layers, self.max_hot_kv_tokens, self.cfg.dsa_idx_dim), dtype=np.float32
            )
        else:
            self._dsa_hot_k = np.zeros((0,), dtype=np.float32)
            self._dsa_hot_v = np.zeros((0,), dtype=np.float32)
            self._dsa_idx_k = np.zeros((0,), dtype=np.float32)

        # CPU/mock state mirrors (skip 30.2 MiB bloat on loom_gpu which uses HAL GDP buffer)
        self._cpu_streams = np.zeros((self.cfg.n_streams, self.cfg.dim), dtype=np.float32)
        if self.backend == "cpu_mock":
            self._cpu_gdp_S = np.zeros(
                (self.cfg.n_gdp_layers, self.cfg.gdp_heads, self.cfg.gdp_kdim, self.cfg.gdp_vdim),
                dtype=np.float32,
            )
            self._cpu_gdp_conv_v = np.zeros(
                (self.cfg.n_gdp_layers, self.cfg.gdp_heads, self.cfg.gdp_hh, self.cfg.gdp_vdim, 3),
                dtype=np.float32,
            )
            self._cpu_gdp_conv_k = np.zeros(
                (self.cfg.n_gdp_layers, self.cfg.gdp_heads, self.cfg.gdp_hh, self.cfg.gdp_kdim, 3),
                dtype=np.float32,
            )
            self._cpu_gdp_conv_q = np.zeros(
                (self.cfg.n_gdp_layers, self.cfg.gdp_heads, self.cfg.gdp_kdim, 3),
                dtype=np.float32,
            )
        else:
            self._cpu_gdp_S = np.zeros((0,), dtype=np.float32)
            self._cpu_gdp_conv_v = np.zeros((0,), dtype=np.float32)
            self._cpu_gdp_conv_k = np.zeros((0,), dtype=np.float32)
            self._cpu_gdp_conv_q = np.zeros((0,), dtype=np.float32)

        # For loom_gpu, initialize GPU buffers first so slab_pool_buf & cache are
        # sized truthfully against live measured VmRSS + HAL device BOs!
        if self.backend == "loom_gpu":
            self._init_loom_gpu(expert_cache_gib)
        else:
            self._init_cache_and_rls(expert_cache_gib)

        assert_rss_within_cap(self.max_rss_gib, tag="engine_init")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if getattr(self, "npu_driver", None) is not None:
            self.npu_driver.close()
        if self.decode_step is not None:
            self.decode_step.close()
            self.decode_step = None
        if self.draft_minmax is not None:
            self.draft_minmax.close()
            self.draft_minmax = None
        if self.suffix_spec is not None:
            self.suffix_spec.close()
            self.suffix_spec = None
        if self.omni_suffix is not None:
            self.omni_suffix.close()
            self.omni_suffix = None
        if self._tlwu_daemon is not None:
            try:
                self._tlwu_daemon.shutdown(timeout_s=3.0)
            except Exception:
                pass
            self._tlwu_daemon = None
        if self._tlwu_selector is not None:
            try:
                self._tlwu_selector.close()
            except Exception:
                pass
            self._tlwu_selector = None
        if self._tlwu_spawner_pool is not None:
            try:
                self._tlwu_spawner_pool.shutdown(wait=False)
            except Exception:
                pass
            self._tlwu_spawner_pool = None
        if self._cb_pool is not None:
            try:
                self._cb_pool.shutdown(wait=False)
            except Exception:
                pass
            self._cb_pool = None
        if self._tlwu_driver is not None:
            self._tlwu_driver.close()
            self._tlwu_driver = None
        if self.warm_prefill_engine is not None:
            self.warm_prefill_engine.close()
            self.warm_prefill_engine = None
        if self.expert_pinner is not None:
            self.expert_pinner.close()
            self.expert_pinner = None
        if self.gdp_edit_ring is not None:
            self.gdp_edit_ring.close()
            self.gdp_edit_ring = None
        if self.gdp_spec_ring is not None:
            self.gdp_spec_ring.close()
            self.gdp_spec_ring = None
        if self.radix_cache is not None:
            self.radix_cache.close()
            self.radix_cache = None
        if self.rls is not None:
            self.rls.close()
            self.rls = None
        if self.cache is not None:
            self.cache.close()
            self.cache = None
        if self.kv_pager is not None:
            self.kv_pager.close()
            self.kv_pager = None
        if self.ckpt_store is not None:
            self.ckpt_store.close()
            self.ckpt_store = None
        self.dense_views.clear()
        self.lut_views.clear()
        self.dense_buf = None
        self.slab_pool_buf = None
        self.slab_alloc = None
        self._penumbra_buf = None
        self._k1_aux_buf = None
        self._k1_zskip_buf = None
        self._k1_shk2_buf = None
        self._cs_buf = None
        self._vk_ws_buf = None
        self._gdp_state_buf = None
        self._dsa_hot_kv_buf = None
        self._ws_buf = None
        self._param_f32_buf = None
        self._ablit_buf = None
        if self.hal is not None:
            self.hal.close()
            self.hal = None
        if self.archive is not None:
            self.archive.close()
            self.archive = None
        if self._tmp_state_dir is not None:
            self._tmp_state_dir.cleanup()
            self._tmp_state_dir = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass  # half-built instance (failed __init__) or interpreter shutdown

    # -----------------------------------------------------------------------
    # Initialization helpers
    # -----------------------------------------------------------------------

    def _compute_safe_cache_bytes(self, requested_gib: float) -> Tuple[int, int]:
        """Dynamically clamps expert slab pool so truthful total RAM (VmRSS + HAL GPU BOs
        + RLS working set + KV + staging ring + verify-K ws) <= max_rss_gib (<= 16.00 GiB, #882 F01).
        Automatically enlarges the resident pool when zero-duplicate Penumbra (+366.3 MiB)
        or NC16-v5 (~+700 MiB) frees dense RAM!
        Returns (pool_bytes, slot_bytes) where slot_bytes >= max(ed.slab_bytes) (4K-aligned).
        """
        excl = {"output.weight"} if self._exclude_output_weight_from_dense else None
        dense_gib = (
            self.archive.estimate_dense_pool_bytes(exclude_tensors=excl) / (1024.0**3)
            if self.archive is not None
            else 0.0
        )
        max_slab = (
            max((int(ed.slab_bytes) for ed in self.archive.expert_toc), default=3 * 1024 * 1024)
            if self.archive is not None
            else 3 * 1024 * 1024
        )
        slot_bytes = align_up(max(max_slab, 64 * 1024), NC16_PAGE_ALIGN)

        # Truthful #882 F01 overhead accounting:
        #   - Penumbra Phase A+B (~1.057 GiB, zero duplicate!) OR legacy Q4_CS (0.39 GiB)
        #   - RLS working set (~115 MiB incl. front_batch + bg_free + h_ring + scratch)
        #   - Live FP32 HAL GDP state (30.2 MiB) + DSA hot KV ring + workspace (~10 MiB)
        #   - SsdKvPager hot RAM cap + WarmPrefill staging ring + ExactRadix cache cap
        #   - Optional --suffix-spec (verify_k ws + 30.2 MiB GDP backup + 32 MiB trie)
        #   - OS/Python/ROCr/IREE/HSACO process overhead (~0.48 GiB)
        if self.backend == "loom_gpu":
            if self._exclude_output_weight_from_dense and self._penumbra_hal_bytes > 0:
                lmh_gib = self._penumbra_hal_bytes / (1024.0**3)
            elif self.enable_lm_head_cs:
                lmh_gib = 0.40
            else:
                lmh_gib = 0.0
            dsa_hot_gib = (
                self.cfg.n_dsa_layers * 2 * self.max_hot_kv_tokens * self.cfg.dsa_head_dim * 4
            ) / (1024.0**3)
            rls_ws_gib = 0.115
            kv_hot_gib = (self.cfg.dsa_hot_ram_cap_bytes / (1024.0**3))
            # WarmPrefillEngine staging ring is lazy/never constructed (stays
            # None); only the radix prefix cache actually reserves RAM.
            warm_gib = (
                self.warm_prefill_radix_ram_mib / 1024.0
                if self.enable_warm_prefill
                else 0.0
            )
            vk_gib = 0.0
            if self.enable_suffix_spec and self.vk_max_k > 0:
                vk_ws_b = decode_verify_k_ws_bytes(
                    self.vk_max_k,
                    self.cfg.vocab_size,
                    int(self.archive.version) if self.archive is not None else 0,
                )
                vk_gib = (vk_ws_b + 32 * 1024 * 1024 + 32 * 1024 * 1024) / (1024.0**3)
            os_rocm_state_gib = 0.56  # Python/ROCr/IREE/HSACO + 30.2 MiB GDP + 10 MiB ws + margin
            reserved_gib = lmh_gib + dsa_hot_gib + rls_ws_gib + kv_hot_gib + warm_gib + vk_gib + os_rocm_state_gib
        else:
            reserved_gib = 0.90

        avail_gib = max(0.0, self.max_rss_gib - dense_gib - reserved_gib)
        if avail_gib < MIN_EXPERT_CACHE_GIB:
            raise MemoryError(
                f"expert cache budget too small: avail={avail_gib:.3f} GiB "
                f"< MIN_EXPERT_CACHE_GIB={MIN_EXPERT_CACHE_GIB:.2f} GiB"
            )
        chosen_gib = min(float(requested_gib), avail_gib) if requested_gib > 0 else avail_gib
        n_slots = max(16, int((chosen_gib * (1024.0**3)) // slot_bytes))
        return n_slots * slot_bytes, slot_bytes

    def _init_cache_and_rls(self, expert_cache_gib: float) -> None:
        if self.archive is not None and len(self.archive.expert_toc) > 0:
            n_items = len(self.archive.expert_toc)
            cap_bytes, slot_bytes = self._compute_safe_cache_bytes(expert_cache_gib)
            self.slab_slot_bytes = slot_bytes
            # Reserve physical spare slots inside slab_pool_buf so intra-layer
            # eviction can NEVER overwrite an active expert slot!
            n_phys_slots = cap_bytes // slot_bytes
            spare = (
                min(n_phys_slots // 8, self.cfg.topk * max(1, self.vk_max_k))
                if self.enable_suffix_spec
                else self.cfg.topk
            )
            spare = max(self.cfg.topk, spare)
            self.cache_capacity_bytes = max(1, n_phys_slots - spare) * slot_bytes
            # Charge each cached item its physical slot_bytes so resident_items <= num_slots strictly.
            # item_exp MUST be flat index moe_idx * n_experts + expert_idx (0..14335) for RLS indexing!
            item_sizes = np.full(n_items, float(slot_bytes), dtype=np.float64)
            item_exp = np.array(
                [int(ed.moe_idx) * self.cfg.n_experts + int(ed.expert_idx) for ed in self.archive.expert_toc],
                dtype=np.int32,
            )
            item_layer = np.array([int(ed.moe_idx) for ed in self.archive.expert_toc], dtype=np.int32)
        else:
            n_items = self.cfg.n_moe_layers * self.cfg.n_experts
            self.slab_slot_bytes = 3 * 1024 * 1024
            item_sizes = np.full(n_items, float(self.slab_slot_bytes), dtype=np.float64)
            item_layer = np.repeat(np.arange(self.cfg.n_moe_layers, dtype=np.int32), self.cfg.n_experts)
            item_exp = np.arange(n_items, dtype=np.int32)
            self.cache_capacity_bytes = int(min(expert_cache_gib, 10.3) * (1024.0**3))

        self.cache = ExpertCacheBridge(
            capacity_bytes=self.cache_capacity_bytes,
            n_layers=self.cfg.n_moe_layers,
            n_experts=self.cfg.n_experts,
            item_sizes=item_sizes,
            item_exp=item_exp,
            item_layer=item_layer,
            policy_ema_rls=True,
            use_v5_dual_ema=self.use_v5_rls_cache,
            burst_guard_reqs=self.rls_burst_guard_reqs,
        )
        self.rls = RlsBridge(
            n_layers=self.cfg.n_moe_layers,
            n_experts=self.cfg.n_experts,
            latent_dim=self.cfg.expert_latent_dim,
            async_bg=True,
            use_v5_default=self.use_v5_rls_cache,
        )

    def _init_loom_gpu(self, expert_cache_gib: float) -> None:
        if self.archive is None:
            raise ValueError("loom_gpu backend requires a valid .nc16 archive path")
        ok, reason = check_gpu_available_for_live_run()
        if not ok:
            raise RuntimeError(f"Refusing to open gfx1151 GPU: {reason}")

        self.hal = LoomGpuHal(self.device_uri)

        # 1. Load pre-compiled gfx1151 HSACO executables (v3 + optional v5, Penumbra, Verify-K)
        hsacos: Dict[str, Tuple[str, List[str], bool]] = {
            "bf16": (
                "nc16_tans_bf16.hsaco",
                [
                    "nc16_tans_bf16_gemv",
                    "nc16_tans_bf16_w2_zskip",
                    "nc16_tans_bf16_w2_zskip_combine",
                ],
                True,
            ),
            "mxfp4": (
                "nc16_tans_mxfp4.hsaco",
                [
                    "nc16_tans_mxfp4_w1_act",
                    "nc16_tans_mxfp4_w1_act_compact",
                    "nc16_tans_mxfp4_w2_zskip",
                    "nc16_tans_mxfp4_w2_raw_zskip",
                    "nc16_tans_mxfp4_w2_raw_compact",
                    "nc16_tans_mxfp4_w2_combine",
                ],
                True,
            ),
            "decode": (
                "nc16_decode_ops.hsaco",
                [
                    "nc16_read_streams_rmsnorm",
                    "nc16_write_streams",
                    "nc16_rmsnorm_f32",
                    "nc16_clamped_relu2",
                    "nc16_vec_add_f32",
                    "nc16_vec_add_write_streams",
                    "nc16_gdp_step",
                    "nc16_dsa_decode",
                    "nc16_dsa_kv_append_bf16",
                    "nc16_dsa_kv_append_bf16_dyn",
                    "nc16_tap_copy",
                ],
                True,
            ),
            "ablit": ("nc16_abliterate.hsaco", ["nc16_abliterate"], True),
            "ablit_v2": (
                "nc16_abliterate_v2.hsaco",
                ["nc16_abliterate_v2"],
                False,
            ),
            "lmh": (
                "nc16_lm_head_cs.hsaco",
                [
                    "nc16_lm_head_cs_screen",
                    "nc16_lm_head_cs_eval_tau",
                    "nc16_lm_head_cs_collect",
                    "nc16_lm_head_cs_tans_eval_ids",
                ],
                not self._exclude_output_weight_from_dense,
            ),
            "v5": (
                "nc16_tans_v5.hsaco",
                [
                    "nc16_tans_bf16_v5",
                    "nc16_tans_bf16_v5_w64",
                    "nc16_tans_bf16_v5_build_ksplit",
                    "nc16_tans_bf16_v5_ksplit",
                    "nc16_tans_bf16_v5_ksplit_combine",
                    "nc16_tans_e8m0_v5_decode",
                    "nc16_tans_e8m0_v5_decode_batch",
                    "nc16_tans_mxfp4_v5_w1",
                    "nc16_tans_mxfp4_v5_w1_batch",
                    "nc16_tans_mxfp4_v5_w2_zskip",
                    "nc16_tans_mxfp4_v5_w2_zskip_batch",
                    "nc16_tans_mxfp4_v5_w2_rm",
                    "nc16_tans_mxfp4_v5_w2_combine",
                    "nc16_tans_mxfp4_v5_w2_combine_rmsnorm",
                ],
                # v6 MoE reuses the v5 wave64 e8m0 scale decode kernels
                # (nc16_tans_e8m0_v5_decode) for its E8M0_SC8 scale payloads.
                self.archive.is_v5 or self.archive.is_v6_or_v7,
            ),
            "penumbra": (
                "nc16_penumbra_lmhead.hsaco",
                [
                    "nc16_penumbra_screen",
                    "nc16_penumbra_screen_w",
                    "nc16_penumbra_eval_tau",
                    "nc16_penumbra_collect",
                    "nc16_penumbra_eval_ids",
                    "nc16_penumbra_fallback_scan",
                    "nc16_penumbra_argmax",
                ],
                self._exclude_output_weight_from_dense,
            ),
            "verify_k": (
                "nc16_verify_k.hsaco",
                [
                    "nc16_tans_bf16_verify_k4",
                    "nc16_tans_bf16_verify_k8",
                    "nc16_tans_bf16_verify_k16",
                    "nc16_tans_bf16_w2_zskip_verify_k4",
                    "nc16_tans_bf16_w2_zskip_verify_k8",
                    "nc16_mxfp4_w1_verify_k",
                    "nc16_mxfp4_w2_raw_verify_k",
                    "nc16_lm_head_verify_k4_screen_q4",
                    "nc16_lm_head_verify_k8_screen_q4",
                    "nc16_lm_head_verify_k16_screen_q4",
                    "nc16_lm_head_verify_k_eval_tau",
                    "nc16_lm_head_verify_k_collect_union",
                    "nc16_lm_head_verify_k_tans_eval_union",
                ],
                # #1045/#1046 + tlwu_spec V6_VERIFY_K_AUDIT: never load the
                # v2/v3 verify_k kernels on a v6 archive. the v3 fallback in
                # VkDispatchUniqueExpertsW1W2 would misdispatch them on v6
                # HUF_PAIR slab layouts (cannot decode SHK2_4W/DWZ-48/HUF_PAIR
                # payloads); v6 verify-k rides the native v6 kernels instead
                # (IsV6Slab branch).
                self.enable_suffix_spec
                and not (self.archive is not None and self.archive.is_v6_or_v7),
            ),
            "verify_k_v5": (
                "nc16_verify_k_v5.hsaco",
                [
                    "nc16_tans_bf16_v5_verify_k4",
                    "nc16_tans_bf16_v5_verify_k8",
                    "nc16_tans_bf16_v5_verify_k16",
                    "nc16_tans_bf16_v5_verify_ksplit_k4",
                    "nc16_tans_bf16_v5_verify_ksplit_k8",
                    "nc16_tans_bf16_v5_verify_ksplit_k16",
                    "nc16_mxfp4_v5_w1_verify_k",
                    "nc16_mxfp4_v5_w1_verify_k_batch",
                    "nc16_mxfp4_v5_w2_zskip_verify_k",
                    "nc16_mxfp4_v5_w2_zskip_verify_k_batch",
                ],
                self.enable_suffix_spec and self.archive.is_v5,
            ),
            "k1_dense": (
                "nc16_k1_dense.hsaco",
                [
                    "nc16_k1_bf16_v5_cr",
                    "nc16_k1_bf16_v5_multi",
                    "nc16_k1_bf16_v5_multi_ks",
                    "nc16_k1_bf16_v5_ksplit",
                    "nc16_k1_ksplit_combine",
                    "nc16_k1_bf16_v5_w2_zskip",
                ],
                self._k1_active,
            ),
            "k1_moe_mix": (
                "nc16_k1_moe_mix.hsaco",
                [
                    "nc16_k1_e8m0_v5_batch",
                    "nc16_k1_mxfp4_v5_w1_batch",
                    "nc16_k1_mxfp4_v5_w2_zskip_batch",
                    "nc16_k1_w2_combine_rmsnorm",
                    "nc16_k1_hc_read_norm",
                    "nc16_k1_hc_read_norm_dual",
                    "nc16_k1_gdp_step_fast",
                    "nc16_k1_gdp_step_fast_gated",
                    "nc16_k1_gpu_route_top10",
                    "nc16_k1_dsa_decode_coop",
                    "nc16_k1_dsa_decode_coop_dyn",
                ],
                self._k1_active,
            ),
            "sfc_bf16": (
                "nc16_sfc_bf16.hsaco",
                [
                    "sfc_bf16_shk2_gemv",
                    "nc16_v6_shk2_multi",
                    "nc16_v6_shk2_ksplit",
                ],
                self._exclude_shk2_from_dense or self.archive.is_v6_or_v7,
            ),
            # v6 native HUF_PAIR MoE expert kernels (wave32, gfx1151)
            "sfc_mxfp4": (
                "nc16_sfc_mxfp4.hsaco",
                [
                    "sfc_mx4_huf_pair_w1",
                    "sfc_mx4_huf_pair_w2_zskip",
                    "sfc_mx4_huf_pair_w2_rm",
                    "nc16_v6_transpose_w2_scales",
                    "nc16_k1_huf_pair_w1_batch",
                    "nc16_k1_huf_pair_w2_zskip_batch",
                ],
                self.archive.is_v6_or_v7,
            ),
            # v6 DWZ-48 dense/shared w2 kernel (optional; dense v6 path)
            "dwz48": (
                "nc16_dense_w2_zskip.hsaco",
                [
                    "nc16_dwz48_w2_zskip",
                ],
                False,
            ),
            # v7 wave32 b128 wide-bitstream kernels (docs/V7_WIDE_BITSTREAM_ABI.md).
            # Required on v7 archives unless NC16_V7_WIDE=0 forces the v6 fallback
            # path; optional otherwise (v6 archives never load them).
            "v7_wide": (
                "nc16_v7_wide_bitstream.hsaco",
                [
                    "nc16_v7_shk2_multi_b128",
                    "nc16_v7_shk2_ksplit_b128",
                    "nc16_v7_shk2_ksplit_fused_b128",
                    "nc16_v7_huf_pair_w1_b128",
                    "nc16_v7_huf_pair_w2_zskip_b128",
                    "nc16_v7_huf_pair_w2_zskip_g16_b128",
                    "nc16_v7_shk2_verify_k4_b128",
                    "nc16_v7_shk2_verify_k8_b128",
                    "nc16_v7_shk2_verify_k16_b128",
                    "nc16_v7_shk2_multi_vk4_b128",
                    "nc16_v7_shk2_multi_vk8_b128",
                    "nc16_v7_shk2_multi_vk16_b128",
                    "nc16_v7_shk2_ksplit_vk4_b128",
                    "nc16_v7_shk2_ksplit_vk8_b128",
                    "nc16_v7_shk2_ksplit_vk16_b128",
                    "nc16_v7_shk2_ksplit_fused_vk4_b128",
                    "nc16_v7_shk2_ksplit_fused_vk8_b128",
                    "nc16_v7_shk2_ksplit_fused_vk16_b128",
                    "nc16_v7_huf_pair_w1_vk_b128",
                ],
                self.archive is not None
                and self.archive.is_v7
                and os.environ.get("NC16_V7_WIDE", "1") != "0",
            ),
            # v7 verify-K megakernel fusions (always-on for K>=2, #1091; required,
            # hard error if missing, zero silent fallback)
            "vk_megakernel": (
                "nc16_vk_megakernel.hsaco",
                [
                    "nc16_vk_hc_read_norm_dual",
                    "nc16_vk_hc_read_norm_xt",
                    "nc16_vk_w2_combine_rmsnorm_xt",
                    "nc16_vk_gdp_step_xt",
                    "nc16_vk_dsa_kv_append",
                    "nc16_vk_dsa_decode_causal",
                ],
                self.archive is not None
                and self.archive.is_v7
                and self.enable_suffix_spec
                and os.environ.get("NC16_V7_WIDE", "1") != "0",
            ),
            # v6/v7 1x-weight-read batched verify-K kernels (SHK2_4W, DWZ-48, HUF_PAIR, micro-ops)
            "verify_k_v6": (
                "nc16_verify_k_v6.hsaco",
                [
                    "nc16_v6_shk2_verify_k4",
                    "nc16_v6_shk2_verify_k8",
                    "nc16_v6_shk2_verify_k16",
                    "nc16_v6_dwz48_w2_zskip_verify_k",
                    "nc16_v6_huf_pair_w1_verify_k_batch",
                    "nc16_v6_huf_pair_w2_zskip_verify_k_batch",
                    "nc16_v6_shk2_multi_vk4",
                    "nc16_v6_shk2_multi_vk8",
                    "nc16_v6_shk2_multi_vk16",
                    "nc16_v6_shk2_ksplit_vk4",
                    "nc16_v6_shk2_ksplit_vk8",
                    "nc16_v6_shk2_ksplit_vk16",
                    "nc16_v6_pen_screen_w_k4",
                    "nc16_v6_pen_screen_w_k8",
                    "nc16_v6_pen_screen_w_k16",
                    "nc16_v6_ksplit_combine_vk",
                    "nc16_v6_hc_read_norm_vk",
                    "nc16_v6_w2_combine_rmsnorm_vk",
                    "nc16_v6_vec_add_write_streams_vk",
                    "nc16_v6_write_streams_vk",
                    "nc16_v6_vk_gpu_route_bucket",
                    "nc16_v6_dwz48_w2_zskip_vk_fast",
                    "nc16_v6_dwz48_w2_zskip_vk8",
                    "nc16_v6_dwz48_w2_zskip_vk4",
                    "nc16_v6_gdp_step_vk",
                    "nc16_v6_copy_vec4_vk",
                    "nc16_v6_transpose_x_vk",
                ],
                self.enable_suffix_spec and self.archive.is_v6_or_v7,
            ),
        }
        for tag, (fname, exports, required) in hsacos.items():
            p = self.hsaco_dir / fname
            if not p.is_file():
                if required:
                    raise FileNotFoundError(f"missing compiled HSACO {p}; run loom-compile first")
                continue
            self.hal.load_hsaco(tag, p)
            for sym in exports:
                self.kernels[sym] = self.hal.lookup_kernel(tag, sym)

        # #1091: v7 verify-K megakernel is always-on for K>=2 with zero silent
        # fallback; fail hard if any required megakernel kernel handle is 0.
        if (
            self.archive is not None
            and self.archive.is_v7
            and self.enable_suffix_spec
            and os.environ.get("NC16_V7_WIDE", "1") != "0"
        ):
            mega_syms = [
                "nc16_v7_shk2_ksplit_vk4_b128",
                "nc16_v7_shk2_ksplit_vk8_b128",
                "nc16_v7_shk2_ksplit_vk16_b128",
                "nc16_v7_shk2_ksplit_fused_vk4_b128",
                "nc16_v7_shk2_ksplit_fused_vk8_b128",
                "nc16_v7_shk2_ksplit_fused_vk16_b128",
                "nc16_vk_hc_read_norm_dual",
                "nc16_vk_hc_read_norm_xt",
                "nc16_vk_w2_combine_rmsnorm_xt",
                "nc16_vk_gdp_step_xt",
                "nc16_vk_dsa_kv_append",
                "nc16_vk_dsa_decode_causal",
            ]
            missing = [s for s in mega_syms if not self.kernels.get(s)]
            if missing:
                raise RuntimeError(
                    "v7 verify-K megakernel requires compiled HSACO handles "
                    f"(zero silent fallback); missing: {missing}"
                )

        # 2. Stream dense BF16 tANS section straight into ONE unified HAL buffer
        #    (excluding output.weight for Penumbra AND excluding 32 raw w2 tensors for K1 ZSKIP!)
        excl: set[str] = set()
        if self._exclude_output_weight_from_dense:
            excl.add("output.weight")
        if self._exclude_w2_from_dense:
            excl |= self._k1_w2_excluded_names
        if self._exclude_shk2_from_dense:
            excl |= self._k1_shk2_excluded_names
        self.dense_buf, self.dense_views, self.lut_views = self.archive.load_dense_into_hal(
            self.hal, max_dense_gib=MAX_DENSE_RAM_GIB, exclude_tensors=excl if excl else None
        )

        # 3. Extract tiny 1D BF16/F32 scalar params into ONE tiny FP32 HAL buffer
        self._build_f32_param_table()

        # 4. Allocate compact workspace, GDP state, DSA hot KV, Penumbra, K1 aux/zskip, and RLS FIRST
        #    so slab_pool_buf is sized against LIVE measured VmRSS + HAL BOs (zero phantom headroom waste!)
        self._alloc_workspace()
        self._alloc_gdp_states()
        dsa_kv_bytes = align_up(
            self.cfg.n_dsa_layers * 2 * self.max_hot_kv_tokens * self.cfg.dsa_head_dim * 4,
            NC16_PAGE_ALIGN,
        )
        self._dsa_hot_kv_buf = self.hal.alloc_buffer(dsa_kv_bytes, min_alignment=NC16_PAGE_ALIGN)
        self._dsa_hot_kv_buf.u8()[:] = 0

        if self.enable_suffix_spec and self.vk_max_k > 0:
            vk_bytes = decode_verify_k_ws_bytes(
                self.vk_max_k,
                self.cfg.vocab_size,
                int(self.archive.version) if self.archive is not None else 0,
            )
            self._vk_ws_buf = self.hal.alloc_buffer(vk_bytes, min_alignment=NC16_PAGE_ALIGN)
            self._vk_ws_buf.u8()[:] = 0

        if self.abliteration is not None and self.abliteration.layer_dirs_bf16:
            self._upload_abliteration_dirs()

        if self._exclude_output_weight_from_dense and self._penumbra_hal_bytes > 0:
            self._penumbra_buf = self.hal.alloc_buffer(
                self._penumbra_hal_bytes, min_alignment=NC16_PAGE_ALIGN
            )
        if self._exclude_w2_from_dense and self._k1_zskip_hal_bytes > 0:
            self._k1_zskip_buf = self.hal.alloc_buffer(
                self._k1_zskip_hal_bytes, min_alignment=NC16_PAGE_ALIGN
            )
        if self._exclude_shk2_from_dense and self._k1_shk2_hal_bytes > 0:
            self._k1_shk2_buf = self.hal.alloc_buffer(
                self._k1_shk2_hal_bytes, min_alignment=NC16_PAGE_ALIGN
            )

        # Initialize RLS now so its working set is already accounted in live VmRSS!
        self.rls = RlsBridge(
            n_layers=self.cfg.n_moe_layers,
            n_experts=self.cfg.n_experts,
            latent_dim=self.cfg.expert_latent_dim,
            async_bg=True,
            use_v5_default=self.use_v5_rls_cache,
        )

        # 5. Live-measured slab pool sizing (strictly <= max_rss_gib = 16.00 GiB, 0 swap!)
        live_rss_gib = process_rss_gib()
        hal_dev_gib = self.hal.total_allocated_bytes / (1024.0**3)
        # Account for k1_aux (~15 MiB with m_ks=1, moe_up ks=4) + embed cache (3 MiB), legacy CS if active, KV hot cap, radix+staging caps, and 76 MiB peak safety margin.
        # warm staging ring (64 MiB) is allocated lazily on first prefill, AFTER this
        # clamp runs, so it must be pre-charged here or decode-time RSS growth breaches
        # the hard 16.00 GiB cap (observed 16.01 GiB peak without this charge).
        extra_res_gib = (
            (22.0 / 1024.0 if self._k1_active else 0.0)
            + (0.40 if (self.enable_lm_head_cs and not self._exclude_output_weight_from_dense) else 0.0)
            + (self.cfg.dsa_hot_ram_cap_bytes / (1024.0**3))
            + (self.warm_prefill_radix_ram_mib / 1024.0 if self.enable_warm_prefill else 0.0)
            + (0.03 if self.enable_suffix_spec else 0.0)
            + 0.075  # ~76 MiB safety margin for Cholesky scratch, slot_hdrs, RLS/Python decode-time growth
        )
        avail_gib = max(0.0, self.max_rss_gib - live_rss_gib - hal_dev_gib - extra_res_gib)
        if avail_gib <= 0.0:
            raise MemoryError(
                f"no RAM left for expert slab pool: live_rss={live_rss_gib:.3f} "
                f"hal_dev={hal_dev_gib:.3f} reserved={extra_res_gib:.3f} GiB"
            )
        chosen_gib = min(float(expert_cache_gib), avail_gib) if expert_cache_gib > 0 else avail_gib
        avail_bytes = int(chosen_gib * (1024.0**3))

        sizes_arr = np.array([int(ed.slab_bytes) for ed in self.archive.expert_toc], dtype=np.int64)
        max_slab = int(sizes_arr.max()) if len(sizes_arr) > 0 else 3 * 1024 * 1024
        uniform_slot = align_up(max(max_slab, 64 * 1024), NC16_PAGE_ALIGN)

        # #1035 packed slab arena (env NC16_PACKED_SLAB_ARENA=1, default 0):
        # variable-size page-granular spans instead of fixed worst-case slots.
        # The policy cache is charged each item's ACTUAL aligned slab bytes
        # (the capacity win); the C++ DecodeContext manages slab_pool_bytes
        # with a PackedSlabArena. Requires the C++ decode-step path (the
        # python fallback MoE path keeps fixed slots and is not packed-aware).
        use_packed = (
            self._packed_slab_arena_env
            and self.archive is not None
            and len(sizes_arr) > 0
        )
        if use_packed:
            gran = 512 if getattr(self.archive, "is_v7", False) else NC16_PAGE_ALIGN
            aligned = np.array([align_up(int(s), gran) for s in sizes_arr], dtype=np.int64)
            max_aligned = int(aligned.max())
            min_aligned = int(aligned.min())
            spare = (
                min(max(16, avail_bytes // max(min_aligned, 1)) // 8,
                    self.cfg.topk * max(1, self.vk_max_k))
                if self.enable_suffix_spec
                else (24 if self.enable_spec_prefetch else self.cfg.topk)
            )
            spare = max(self.cfg.topk, spare)
            reserve_bytes = spare * max_aligned
            self._slab_class_counts = (0, 0, 0)
            self._slab_class_cache_caps = (0, 0, 0)
            self._slab_class_slot_bytes = (0, 0, 0)
            pool_bytes = avail_bytes
            self.cache_capacity_bytes = int(max(min_aligned, avail_bytes - reserve_bytes))
            # dense slot ids must cover the worst-case simultaneous resident
            # count (capacity // smallest item) plus the spare slots.
            n_slots = self.cache_capacity_bytes // max(min_aligned, 1) + spare
            # Audit: GPU 1-CB slot descriptor table (kGpuSlotDescMaxSlots =
            # 4096 in runtime/nc16_decode_internal.h) only supports slot ids
            # < 4096; SyncGpuSlotEntry drops higher ids.  The 4096 smallest
            # v7 slabs total > 10.67 GiB, above the <= 10.5 GiB expert budget,
            # so capping the dense slot count at 4096 never binds before the
            # byte capacity and keeps every slot GPU-descriptor-addressable.
            self._slab_total_slots = int(
                max(16, min(n_slots, len(sizes_arr), 4096))
            )
            self.slab_slot_bytes = int(align_up(max_aligned, NC16_PAGE_ALIGN))  # bounce pool + legacy mirror (4K O_DIRECT aligned)
            self._packed_slab_granularity = int(gran)
            self._packed_slab_active = True
            # charge the policy cache each item's actual aligned bytes
            item_sizes = aligned.astype(np.float64)
            use_mc = False
        else:
            self._packed_slab_active = False
            self._packed_slab_granularity = 0

        # 3-class slab pool for v5 (eliminates fixed-slot padding -> +70..100 extra resident slots!)
        use_mc = (
            (not use_packed)
            and self.enable_multiclass_slabs
            and self.archive.is_v5
            and not self.enable_suffix_spec
            and len(sizes_arr) > 0
            and uniform_slot >= 2960 * 1024
        )
        if use_mc:
            s0 = 2752 * 1024
            s1 = 2956 * 1024
            s2 = uniform_slot
            n_outliers = int((sizes_arr > s1).sum())
            n_small_avail = int((sizes_arr <= s0).sum())
            n2 = max(1, min(n_outliers, 32))
            est_tot = max(64, avail_bytes // s1)
            # Allocate ~16.5% of slots to Class 0 (<=2752 KiB: M00..M03 Lagrange-boosted experts!)
            n0 = min(n_small_avail, max(64, int(est_tot * 0.165)))
            rem_bytes = avail_bytes - n2 * s2 - n0 * s0
            if rem_bytes < 64 * s1:
                use_mc = False
            else:
                n1 = rem_bytes // s1
                spare0 = 14 if self.enable_spec_prefetch else 10
                spare1 = 18 if self.enable_spec_prefetch else 10
                cap0 = max(1, n0 - spare0)
                cap1 = max(1, n1 - spare1)
                cap2 = n2
                pool_bytes = n0 * s0 + n1 * s1 + n2 * s2
                self._slab_class_counts = (int(n0), int(n1), int(n2))
                self._slab_class_cache_caps = (int(cap0), int(cap1), int(cap2))
                self._slab_class_slot_bytes = (int(s0), int(s1), int(s2))
                self._slab_total_slots = int(n0 + n1 + n2)
                self.slab_slot_bytes = int(s2)
                self.cache_capacity_bytes = int(cap0 * s0 + cap1 * s1 + cap2 * s2)
                item_sizes = np.where(
                    sizes_arr <= s0, float(s0), np.where(sizes_arr <= s1, float(s1), float(s2))
                ).astype(np.float64)

        if not use_mc and not use_packed:
            self._slab_class_counts = (0, 0, 0)
            self._slab_class_cache_caps = (0, 0, 0)
            self._slab_class_slot_bytes = (0, 0, 0)
            n_phys = max(16, avail_bytes // uniform_slot)
            pool_bytes = n_phys * uniform_slot
            spare = (
                min(n_phys // 8, self.cfg.topk * max(1, self.vk_max_k))
                if self.enable_suffix_spec
                else (24 if self.enable_spec_prefetch else self.cfg.topk)
            )
            spare = max(self.cfg.topk, spare)
            self._slab_total_slots = int(n_phys)
            self.slab_slot_bytes = int(uniform_slot)
            self.cache_capacity_bytes = int(max(1, n_phys - spare) * uniform_slot)
            item_sizes = np.full(len(sizes_arr), float(uniform_slot), dtype=np.float64)

        self.slab_pool_buf = self.hal.alloc_direct_io_buffer(pool_bytes, min_alignment=NC16_PAGE_ALIGN)
        self.slab_alloc = _SlabSlotAllocator(self.slab_pool_buf, slot_bytes=self.slab_slot_bytes)

        item_exp = np.array(
            [int(ed.moe_idx) * self.cfg.n_experts + int(ed.expert_idx) for ed in self.archive.expert_toc],
            dtype=np.int32,
        )
        item_layer = np.array([int(ed.moe_idx) for ed in self.archive.expert_toc], dtype=np.int32)
        self.cache = ExpertCacheBridge(
            capacity_bytes=self.cache_capacity_bytes,
            n_layers=self.cfg.n_moe_layers,
            n_experts=self.cfg.n_experts,
            item_sizes=item_sizes,
            item_exp=item_exp,
            item_layer=item_layer,
            policy_ema_rls=True,
            use_v5_dual_ema=self.use_v5_rls_cache,
            burst_guard_reqs=self.rls_burst_guard_reqs,
        )

        # 6. Build C++ 72-sublayer decode step context + Penumbra + K1 fast path
        self._init_cpp_decode_step()

        # 7. Boot order_table preloader (NC16_BOOT_PRELOAD, default 1): warm the
        #    expert cache with the top-ranked order_table experts so token 0
        #    starts warm. Fills existing pool slots only (zero extra RAM).
        self._boot_preload_order_table()

        self.assert_total_ram_within_cap(tag="loom_gpu_init")

    def _expert_item_map_cached(self) -> Dict[tuple, int]:
        """(moe_idx, expert_idx) -> expert_toc item id (cached)."""
        if self._expert_item_map is None:
            m: Dict[tuple, int] = {}
            if self.archive is not None:
                for iid, ed in enumerate(self.archive.expert_toc):
                    m[(int(ed.moe_idx), int(ed.expert_idx))] = iid
            self._expert_item_map = m
        return self._expert_item_map

    def _boot_preload_order_table(self) -> None:
        """Boot order_table preloader (NC16_BOOT_PRELOAD, default 1; cap via
        NC16_BOOT_PRELOAD_MAX, default 1024 experts).

        Reads the embedded v6 order_table (28 KiB, layout
        order_table[moe_layer][slot] -> expert_idx) and sequentially preloads
        the top-ranked experts (lowest slot indices of every layer) into FREE
        slab-pool slots through nc16_decode_preload_experts, so token 0 starts
        warm. Fills existing pool slots only: zero extra RAM above the
        already-allocated pool (verified by assert_total_ram_within_cap right
        after). NOTE: current v6.nc16 files ship the identity mapping (packer
        fallback); the preloader consumes whatever ordering the table carries.
        """
        self.boot_preload_stats = {"enabled": False}
        if (
            not self.boot_preload
            or self.decode_step is None
            or self.archive is None
            or not getattr(self.archive, "is_v6_or_v7", getattr(self.archive, "is_v6", False))
        ):
            return
        table = self.archive.read_order_table()
        if table is None or table.size == 0:
            return
        n_layers = int(self.cfg.n_moe_layers)
        n_experts = int(self.cfg.n_experts)
        total_cap = int(os.environ.get("NC16_BOOT_PRELOAD_MAX", "1024"))
        if total_cap <= 0 or n_layers <= 0 or n_experts <= 0:
            return
        per_layer = max(1, (total_cap + n_layers - 1) // n_layers)
        item_of = self._expert_item_map_cached()
        ids: List[int] = []
        seen: set = set()
        rows = min(n_layers, int(table.size) // max(1, n_experts))
        for mi in range(rows):
            row = table[mi * n_experts : (mi + 1) * n_experts]
            for p in range(min(per_layer, int(row.size))):
                e = int(row[p])
                key = (mi, e)
                if key in seen:
                    continue
                iid = item_of.get(key)
                if iid is None:
                    continue
                seen.add(key)
                ids.append(iid)
        if not ids:
            return
        t0 = time.perf_counter()
        loaded = self.decode_step.preload_experts(np.asarray(ids, dtype=np.int32))
        wall = time.perf_counter() - t0
        self.boot_preload_stats = {
            "enabled": True,
            "requested": len(ids),
            "loaded": int(loaded),
            "wall_sec": round(wall, 3),
            "table_entries": int(table.size),
        }

    def _warm_seed_from_prefill_hist(self) -> None:
        """Prefill-histogram warm seeding (NC16_WARM_SEED=1 enables, default off; top-k per
        layer via NC16_WARM_SEED_TOPK, default 128).

        Reads the host-side router activation histogram accumulated in C++
        during this request's prefill steps, stores the 28 KiB
        (28 layers x 128 entries x (u32 item_id, u32 count)) histogram in
        last_prefill_histogram (state-struct handoff), and seeds the expert
        cache with the prompt's hottest experts via preload_experts (loaded
        counts physical slot reads only; already-resident candidates are not
        counted). No-ops when prefill never stepped the GPU decode (NPU
        prefill paths produce no parent-side histogram)."""
        self.warm_seed_stats = {"enabled": False}
        if not self.warm_seed or self.decode_step is None or self.backend != "loom_gpu":
            return
        n_layers = int(self.cfg.n_moe_layers)
        n_experts = int(self.cfg.n_experts)
        res = self.decode_step.read_router_hist(n_layers * n_experts, reset=True)
        if res is None:
            return
        counts, tokens = res
        if tokens <= 0 or counts.size == 0 or not counts.any():
            self.warm_seed_stats = {
                "enabled": True,
                "seeded": 0,
                "hist_tokens": int(tokens),
            }
            return
        topk = max(1, int(os.environ.get("NC16_WARM_SEED_TOPK", "128")))
        counts = counts.reshape(n_layers, n_experts)
        item_of = self._expert_item_map_cached()
        blob = np.zeros((n_layers, topk, 2), dtype=np.uint32)
        ids: List[int] = []
        arange = np.arange(n_experts, dtype=np.int64)
        for mi in range(n_layers):
            row = counts[mi].astype(np.int64)
            # descending count, ties broken by lower expert idx (deterministic)
            order = np.lexsort((arange, -row))
            n = 0
            for e in order:
                c = int(row[e])
                if c <= 0 or n >= topk:
                    break
                iid = item_of.get((mi, int(e)))
                if iid is None:
                    continue
                blob[mi, n, 0] = int(iid)
                blob[mi, n, 1] = c
                ids.append(iid)
                n += 1
        # 28 KiB state-struct handoff (28 x 128 x 8 B when topk == 128)
        self.last_prefill_histogram = blob.tobytes()
        loaded = (
            self.decode_step.preload_experts(np.asarray(ids, dtype=np.int32))
            if ids
            else 0
        )
        self.warm_seed_stats = {
            "enabled": True,
            "hist_tokens": int(tokens),
            "candidates": len(ids),
            "loaded": int(loaded),
            "hist_bytes": len(self.last_prefill_histogram),
        }

    def v7_wide_active(self) -> bool:
        """True when the v7 wave32 b128 wide-bitstream kernels should drive
        decode: archive version == 7, env override NC16_V7_WIDE != 0, and all
        7 b128 kernel handles resolved (docs/V7_WIDE_BITSTREAM_ABI.md)."""
        if self.archive is None or not self.archive.is_v7 or not self._v7_wide_env:
            return False
        return all(
            self.kernels.get(sym, 0)
            for sym in (
                "nc16_v7_shk2_multi_b128",
                "nc16_v7_shk2_ksplit_b128",
                "nc16_v7_huf_pair_w1_b128",
                "nc16_v7_huf_pair_w2_zskip_b128",
                "nc16_v7_shk2_verify_k4_b128",
                "nc16_v7_shk2_verify_k8_b128",
                "nc16_v7_shk2_verify_k16_b128",
            )
        )

    def memory_budget_breakdown(self) -> dict:
        """Truthful #882 F01 total memory breakdown (VmRSS + HAL device BOs + RLS working set
        + KV pager + WarmPrefill staging/radix + Verify-K workspace; zero hidden buffers!)."""
        vm_rss = process_rss_gib()
        vm_hwm = process_hwm_gib()
        hal_dev = (self.hal.total_allocated_bytes / (1024.0**3)) if self.hal is not None else 0.0
        hal_imp = (self.hal.total_imported_bytes / (1024.0**3)) if self.hal is not None else 0.0
        rls_persist = (self.rls.ram_bytes / (1024.0**3)) if self.rls is not None else 0.0
        rls_ws = (self.rls.working_set_bytes / (1024.0**3)) if self.rls is not None else 0.0
        kv_hot = (self.kv_pager.stats().get("hot_resident_bytes", 0) / (1024.0**3)) if self.kv_pager else 0.0
        warm_staging = (
            (self.warm_prefill_engine.staging_ring_bytes / (1024.0**3))
            if self.warm_prefill_engine is not None
            else 0.0
        )
        radix_ram = (
            (self.radix_cache.stats().get("ram_bytes", 0) / (1024.0**3))
            if self.radix_cache is not None
            else 0.0
        )
        suffix_ram = (
            (self.omni_suffix.stats().memory_bytes / (1024.0**3))
            if self.omni_suffix is not None
            else (
                (self.suffix_spec.stats().memory_bytes / (1024.0**3))
                if self.suffix_spec is not None
                else 0.0
            )
        )
        gdp_ring_ram = (
            (
                (self.gdp_spec_ring.total_ram_bytes if self.gdp_spec_ring is not None else 0)
                + (
                    self.gdp_edit_ring.stats().resident_ram_bytes
                    if self.gdp_edit_ring is not None
                    else 0
                )
            )
            / (1024.0**3)
        )
        dense_bo = (self.dense_buf.nbytes / (1024.0**3)) if self.dense_buf is not None else 0.0
        pen_bo = (self._penumbra_buf.nbytes / (1024.0**3)) if self._penumbra_buf is not None else 0.0
        k1_aux_bo = (self._k1_aux_buf.nbytes / (1024.0**3)) if self._k1_aux_buf is not None else 0.0
        k1_zs_bo = (self._k1_zskip_buf.nbytes / (1024.0**3)) if self._k1_zskip_buf is not None else 0.0
        cs_bo = (self._cs_buf.nbytes / (1024.0**3)) if self._cs_buf is not None else 0.0
        slab_pool = (self.slab_pool_buf.nbytes / (1024.0**3)) if self.slab_pool_buf is not None else 0.0
        vk_bo = (self._vk_ws_buf.nbytes / (1024.0**3)) if self._vk_ws_buf is not None else 0.0
        # Host-imported BOs (slab_pool_buf) + RLS + KV + radix + suffix live inside Linux VmRSS;
        # device-only HAL BOs (dense_buf, penumbra_buf, k1_aux, k1_zskip, gdp_state, dsa_hot_kv, ws, vk_ws) are VM_PFNMAP.
        live_total = vm_rss + hal_dev
        peak_total = vm_hwm + hal_dev
        n_slots = (
            int(self._slab_total_slots)
            if self._slab_total_slots > 0
            else (int(self.slab_alloc.num_slots) if self.slab_alloc is not None else 0)
        )
        return {
            "vm_rss_gib": round(vm_rss, 4),
            "vm_hwm_gib": round(vm_hwm, 4),
            "hal_device_bo_gib": round(hal_dev, 4),
            "hal_host_imported_gib": round(hal_imp, 4),
            "live_total_gib": round(live_total, 4),
            "peak_total_gib": round(peak_total, 4),
            "cap_gib": self.max_rss_gib,
            "dense_bo_gib": round(dense_bo, 4),
            "penumbra_bo_gib": round(pen_bo, 4),
            "k1_aux_bo_gib": round(k1_aux_bo, 4),
            "k1_zskip_bo_gib": round(k1_zs_bo, 4),
            "legacy_cs_bo_gib": round(cs_bo, 4),
            "slab_pool_gib": round(slab_pool, 4),
            "slab_slots": n_slots,
            "slab_cache_slots": int(sum(self._slab_class_cache_caps))
            if self._slab_class_counts[0] > 0
            else int(self.cache_capacity_bytes // max(1, self.slab_slot_bytes)),
            "slab_multiclass": self._slab_class_counts if self._slab_class_counts[0] > 0 else None,
            "slab_slot_mib": round(self.slab_slot_bytes / (1024.0 * 1024.0), 3),
            "vk_ws_bo_gib": round(vk_bo, 4),
            "rls_persistent_mib": round(rls_persist * 1024.0, 2),
            "rls_working_set_mib": round(rls_ws * 1024.0, 2),
            "kv_pager_hot_mib": round(kv_hot * 1024.0, 2),
            "warm_staging_ring_mib": round(warm_staging * 1024.0, 2),
            "warm_radix_ram_mib": round(radix_ram * 1024.0, 2),
            "suffix_trie_mib": round(suffix_ram * 1024.0, 2),
            "gdp_ring_ram_mib": round(gdp_ring_ram * 1024.0, 2),
        }

    def total_ram_gib(self) -> Tuple[float, float, float]:
        """Returns (vm_rss_gib, hal_gpu_gib, total_ram_gib) including unified GPU BOs."""
        vm_rss = process_rss_gib()
        hal_gib = (self.hal.total_allocated_bytes / (1024.0**3)) if self.hal is not None else 0.0
        return vm_rss, hal_gib, vm_rss + hal_gib

    def assert_total_ram_within_cap(self, tag: str = "") -> Tuple[float, float]:
        vm_rss, hal_gib, tot = self.total_ram_gib()
        vm_hwm = process_hwm_gib()
        tot_peak = vm_hwm + hal_gib
        if tot > self.max_rss_gib or tot_peak > self.max_rss_gib:
            raise MemoryError(
                f"[{tag}] Total RAM budget exceeded: VmRSS={vm_rss:.3f} + HAL={hal_gib:.3f} "
                f"= {tot:.3f} GiB (peak {tot_peak:.3f} GiB) > cap {self.max_rss_gib:.2f} GiB"
            )
        return tot, tot_peak

    def _build_f32_param_table(self) -> None:
        assert self.hal is not None and self.dense_buf is not None
        # Collect all small 1D/control tensors that GPU kernels consume as f32
        f32_arrays: Dict[str, np.ndarray] = {}
        suffixes = (
            ".read_logit",
            ".write_logit",
            ".retention_logit",
            ".A_log",
            ".dt_bias",
            ".router_biases",
        )
        for name, v in self.dense_views.items():
            if any(name.endswith(s) for s in suffixes):
                raw = self.dense_buf.u8(v.stream0_off, v.stream0_bytes)
                if v.dtype == NC16_DTYPE_F32:
                    f32_arrays[name] = raw.view(np.float32).copy()
                elif v.dtype == NC16_DTYPE_BF16:
                    f32_arrays[name] = _bf16_bytes_to_f32(raw).copy()

        # Also store constant KVALUES_MXFP4_I32 (64 B) and zeroed slot-id [0] (64 B)
        cur = 0
        entries: List[Tuple[str, np.ndarray, int]] = []
        kv_arr = np.array(KVALUES_MXFP4_I32, dtype=np.int32)
        entries.append(("__kvalues_mxfp4__", kv_arr.view(np.uint8), cur))
        cur = align_up(cur + kv_arr.nbytes, 64)
        zero_id = np.zeros(1, dtype=np.int32)
        entries.append(("__slot_id_zero__", zero_id.view(np.uint8), cur))
        cur = align_up(cur + zero_id.nbytes, 64)

        for name, arr in sorted(f32_arrays.items()):
            entries.append((name, arr.view(np.uint8), cur))
            cur = align_up(cur + arr.nbytes, 64)

        total_sz = max(4096, align_up(cur, NC16_PAGE_ALIGN))
        self._param_f32_buf = self.hal.alloc_buffer(total_sz, min_alignment=NC16_PAGE_ALIGN)
        for name, u8, off in entries:
            self._param_f32_buf.u8(off, len(u8))[:] = u8
            self._param_f32[name] = (off, len(u8))

    def _alloc_workspace(self) -> None:
        assert self.hal is not None
        specs = [
            ("streams", 3 * 3072 * 4),
            ("x_norm", 3072 * 4),
            ("routed_in", 3072 * 4),
            ("router_logits", 512 * 4),
            ("h_lat", 768 * 4),
            ("h_act", 10 * 4096 * 4),
            ("chunk_cnt", 10 * 32 * 4),
            ("chunk_col", 10 * 4096 * 4),
            ("chunk_val", 10 * 4096 * 4),
            ("top_w", 10 * 4),
            ("w1_desc", 10 * 64),  # 64B-strided per slot -> 0 false sharing
            ("w2_desc", 10 * 64),
            ("slot_out", 10 * 32 * 768 * 4),
            ("routed_sum", 768 * 4),
            ("routed_norm", 768 * 4),
            ("routed_out", 3072 * 4),
            ("shared_in", 3072 * 4),
            ("shared_z", 4096 * 4),
            ("shared_a", 4096 * 4),
            ("shared_out", 3072 * 4),
            ("mlp_z", 12288 * 4),
            ("mlp_a", 12288 * 4),
            ("zskip_partial", 32 * 3072 * 4),
            ("upd", 3072 * 4),
            ("gdp_gate", 1536 * 4),
            ("gdp_v", 4608 * 4),
            ("gdp_k", 9216 * 4),
            ("gdp_q", 3072 * 4),
            ("gdp_beta", 72 * 4),
            ("gdp_decay", 24 * 4),
            ("gdp_y", 1536 * 4),
            ("dsa_q", 4096 * 4),
            ("dsa_k", 256 * 4),
            ("dsa_v", 256 * 4),
            ("dsa_o", 4096 * 4),
            ("dsa_idx_qin", self.cfg.dim * 4),
            ("dsa_idx_q", self.cfg.dsa_idx_heads * self.cfg.dsa_idx_dim * 4),
            ("dsa_idx_k", self.cfg.dsa_idx_dim * 4),
            ("dsa_idx_w", self.cfg.dsa_idx_heads * 4),
            ("dsa_k_ctx", self.cfg.dsa_topk * 256 * 4),  # 2 MiB gathered K
            ("dsa_v_ctx", self.cfg.dsa_topk * 256 * 4),  # 2 MiB gathered V
            ("logits", self.cfg.vocab_size * 4),         # 1 MiB exact FP32 logits (also CS ub)
            ("cs_shard_ids", 256 * 4),
            ("cs_shard_q", 256 * 4),
            ("cs_shard_logits", 64 * 4),
            ("cs_tau", 64),
            ("cs_surv_cnt", 64),
            ("cs_overflow", 64),
            ("cs_surv_ids", 16384 * 4),
            ("cs_surv_logits", 16384 * 4),
            ("v5_sc_desc", 320 * 64),
            ("v5_w1_scales", 10 * 64 * 24 * 64),
            ("v5_w2_scales", 10 * 768 * 128),
            ("v5_alive_idx", 10 * 4096 * 2),
            ("pen_fb_ids", 256 * 4),
            ("pen_fb_logits", 256 * 4),
            ("pen_out_id", 64),
            ("pen_out_logit", 64),
            ("pen_full_ids", 16384 * 4),
            ("pen_full_cnt", 64),
            ("k1_ks_partial", 256 * 3072 * 4),
            ("k1_ks_partial2", 32 * 768 * 4),
            ("k1_ks_partial3", 4 * 20 * 512 * 4),
            ("k1_spec_routed_in", 4 * 3072 * 4),
            ("k1_spec_router_logits", 4 * 512 * 4),
            ("k1_gdp_multi_y", 18688 * 4),
            ("k1_dsa_multi_y", 4608 * 4),
            ("k1_dsa_po", 8 * 16 * 256 * 4),
            ("k1_dsa_ml", 8 * 16 * 2 * 4),
            ("k1_dsa_done", 64),
            ("k1_e8_desc", 2048),
            ("k1_w1_desc", 2048),
            ("k1_w2_desc", 2048),
            # v6 HUF_PAIR MoE staging (mirrors kV6Moe* in nc16_decode_step.cc;
            # appended so all prior slice offsets are unchanged). Sizes use the
            # c++ physical-slot cap kV6MoeMaxSubset = 10.
            ("v6_top_ids", 10 * 4),
            ("v6_top_w", 10 * 4),
            ("v6_huf_desc", self.cfg.n_experts * 8 * 4),
            ("v6_w2_xpose", 10 * 768 * 128),
            ("v6_alive_idx", 10 * (4096 * 2 + 32)),
            # second exp_desc bank: the w2 staging must not clobber the w1 rows
            # (host stages the whole token command buffer before submit)
            ("v6_huf_desc_w2", self.cfg.n_experts * 8 * 4),
        ]
        cur = 0
        self._ws = {}
        for name, nbytes in specs:
            self._ws[name] = (cur, nbytes)
            cur = align_up(cur + nbytes, 256)
        total = align_up(cur, NC16_PAGE_ALIGN)
        self._ws_buf = self.hal.alloc_buffer(total, min_alignment=NC16_PAGE_ALIGN)
        self._ws_buf.u8()[:] = 0

    def _alloc_gdp_states(self) -> None:
        assert self.hal is not None
        per_layer_S = 24 * 128 * 64 * 4
        per_layer_cv = 24 * 3 * 64 * 3 * 4
        per_layer_ck = 24 * 3 * 128 * 3 * 4
        per_layer_cq = 24 * 128 * 3 * 4

        cur = 0
        self._gdp_offs = []
        for _ in range(self.cfg.n_gdp_layers):
            entry = {}
            for key, sz in (("S", per_layer_S), ("cv", per_layer_cv), ("ck", per_layer_ck), ("cq", per_layer_cq)):
                entry[key] = (cur, sz)
                cur = align_up(cur + sz, 256)
            self._gdp_offs.append(entry)
        total = align_up(cur, NC16_PAGE_ALIGN)
        self._gdp_state_buf = self.hal.alloc_buffer(total, min_alignment=NC16_PAGE_ALIGN)
        self._gdp_state_buf.u8()[:] = 0

    def _upload_abliteration_dirs(self) -> None:
        assert self.hal is not None and self.abliteration is not None
        ab = self.abliteration
        cur = 0
        items = []
        if ab.is_v2:
            # NCAB v2: per block upload D_det[2, D] bf16 + U[3, rank, D] bf16
            # + b_anchor[3, 4] f32, each 64 B-aligned (mirrors the wire format).
            for bidx in sorted(ab.blocks_v2):
                e = ab.blocks_v2[bidx]
                det = np.ascontiguousarray(e.det_bf16, dtype="<u2")
                bas = np.ascontiguousarray(e.basis_bf16, dtype="<u2")
                anc = np.ascontiguousarray(e.b_anchor, dtype="<f4")
                items.append((bidx, 2, det, bas, anc, e))
                cur = align_up(cur + det.nbytes, 64)
                cur = align_up(cur + bas.nbytes, 64)
                cur = align_up(cur + anc.nbytes, 64)
        else:
            for bidx, arr in sorted(ab.layer_dirs_bf16.items()):
                items.append((bidx, 1, arr, None, None, None))
                cur = align_up(cur + arr.nbytes, 64)
        self._ablit_buf = self.hal.alloc_buffer(max(4096, align_up(cur, NC16_PAGE_ALIGN)))
        self._ablit_offs = {}
        off = 0
        for bidx, kind, a, b, c, e in items:
            if kind == 2:
                det_off = off
                off = align_up(off + a.nbytes, 64)
                bas_off = off
                off = align_up(off + b.nbytes, 64)
                anc_off = off
                off = align_up(off + c.nbytes, 64)
                self._ablit_buf.u8(det_off, a.nbytes)[:] = a.view(np.uint8).ravel()
                self._ablit_buf.u8(bas_off, b.nbytes)[:] = b.view(np.uint8).ravel()
                self._ablit_buf.u8(anc_off, c.nbytes)[:] = c.view(np.uint8).ravel()
                self._ablit_offs[bidx] = {
                    "kind": 2,
                    "det_off": det_off, "det_len": int(a.nbytes),
                    "basis_off": bas_off, "basis_len": int(b.nbytes),
                    "anchor_off": anc_off, "anchor_len": int(c.nbytes),
                    "rank": int(e.rank),
                    "entry": e,
                }
            else:
                self._ablit_buf.u8(off, a.nbytes)[:] = a.view(np.uint8).ravel()
                self._ablit_offs[bidx] = {
                    "kind": 1, "off": off, "bytes": int(a.nbytes),
                    "rank": int(a.shape[1]),
                }
                off = align_up(off + a.nbytes, 64)

    def _init_cpp_decode_step(self) -> None:
        """Builds flat C++ 72-sublayer decode context (zero Python/ctypes overhead per layer)
        and optionally loads/builds the 397 MiB exact Cauchy-Schwarz lm_head index."""
        assert self.hal is not None and self.archive is not None
        assert self.dense_buf is not None and self._param_f32_buf is not None
        assert self.slab_pool_buf is not None and self.slab_alloc is not None
        assert self._ws_buf is not None and self._gdp_state_buf is not None
        assert self._dsa_hot_kv_buf is not None
        assert self.cache is not None and self.rls is not None

        def _lin(name: str) -> Nc16DenseLinDesc:
            if name not in self.dense_views:
                td = self.archive.dense_toc[name]
                return Nc16DenseLinDesc(
                    n_out=int(td.shape[0]),
                    k_in=int(td.shape[1]),
                    codec=int(td.codec),
                    table_id=int(td.table_id),
                    flags=int(td.flags),
                    reserved0=int(td.reserved0),
                    pad0=0,
                    s0_off=0,
                    s0_len=0,
                    s1_off=0,
                    s1_len=0,
                    s2_off=0,
                    s2_len=0,
                )
            v = self.dense_views[name]
            return Nc16DenseLinDesc(
                n_out=int(v.shape[0]),
                k_in=int(v.shape[1]),
                codec=int(v.codec),
                table_id=int(v.table_id),
                flags=int(v.flags),
                reserved0=int(v.reserved0),
                pad0=0,
                s0_off=int(v.stream0_off),
                s0_len=int(v.stream0_bytes),
                s1_off=int(v.stream1_off),
                s1_len=int(v.stream1_bytes),
                s2_off=int(v.stream2_off),
                s2_len=int(v.stream2_bytes),
            )

        def _raw_sl(name: str) -> Nc16BufSlice:
            v = self.dense_views[name]
            return Nc16BufSlice(int(v.stream0_off), int(v.stream0_bytes))

        def _p32_sl(name: str) -> Nc16BufSlice:
            off, sz = self._param_f32[name]
            return Nc16BufSlice(int(off), int(sz))

        def _ws_sl(name: str) -> Nc16BufSlice:
            off, sz = self._ws[name]
            return Nc16BufSlice(int(off), int(sz))

        ltype_map = {
            "mlp": NC16_BLOCK_MLP,
            "linear_attention": NC16_BLOCK_LINEAR_ATTN,
            "shortcut_moe_gdp": NC16_BLOCK_SHORTCUT_MOE_GDP,
            "shortcut_moe_attn": NC16_BLOCK_SHORTCUT_MOE_ATTN,
        }

        blocks_arr = (Nc16BlockDesc * len(self.schedule))()
        for i, spec in enumerate(self.schedule):
            bd = blocks_arr[i]
            bd.block_idx = int(spec.block_idx)
            bd.sub_idx = int(spec.sub_idx)
            bd.ltype = int(ltype_map[spec.ltype])
            bd.gdp_idx = int(spec.gdp_idx)
            bd.dsa_idx = int(spec.dsa_idx)
            bd.moe_idx = int(spec.moe_idx)
            bd.mlp_idx = int(spec.mlp_idx)
            if spec.block_idx in self._ablit_offs:
                ao = self._ablit_offs[spec.block_idx]
                bd.ablit_rank = int(ao["rank"])
                if ao["kind"] == 2:
                    e = ao["entry"]
                    bd.ablit_det_slice = Nc16BufSlice(int(ao["det_off"]), int(ao["det_len"]))
                    bd.ablit_basis_slice = Nc16BufSlice(int(ao["basis_off"]), int(ao["basis_len"]))
                    bd.ablit_anchor_slice = Nc16BufSlice(int(ao["anchor_off"]), int(ao["anchor_len"]))
                    # Legacy view: basis slice (keeps old code paths sane).
                    bd.ablit_slice = Nc16BufSlice(int(ao["basis_off"]), int(ao["basis_len"]))
                    bd.ablit_tau_ref = float(e.tau_ref)
                    bd.ablit_tau_harm = float(e.tau_harm)
                    bd.ablit_alpha_v2 = float(e.alpha)
                    bd.ablit_ramp = float(e.ramp_width)
                    for _i, _w in enumerate(e.read_w):
                        bd.ablit_read_w[_i] = float(_w)
                    bd.ablit_norm_preserve_v2 = int(e.norm_preserve)
                    bd.ablit_v2 = 1
                else:
                    bd.ablit_slice = Nc16BufSlice(int(ao["off"]), int(ao["bytes"]))
            p = f"layers.{spec.sub_idx}."

            if spec.ltype == "mlp":
                bd.ffn_read_logit = _p32_sl(p + "ffn_connection.reader.read_logit")
                bd.ffn_norm_w = _raw_sl(p + "ffn_norm.weight")
                bd.ffn_write_logit = _p32_sl(p + "ffn_connection.writer.write_logit")
                bd.ffn_ret_logit = _p32_sl(p + "ffn_connection.writer.discount.retention_logit")
                bd.mlp_w1 = _lin(p + "ffn.ffn.w1.weight")
                bd.mlp_w2 = _lin(p + "ffn.ffn.w2.weight")
            elif spec.ltype == "linear_attention":
                bd.attn_read_logit = _p32_sl(p + "attention_connection.reader.read_logit")
                bd.attn_norm_w = _raw_sl(p + "attention_norm.weight")
                bd.attn_write_logit = _p32_sl(p + "attention_connection.writer.write_logit")
                bd.attn_ret_logit = _p32_sl(p + "attention_connection.writer.discount.retention_logit")
                ap = p + "attention."
                bd.gdp_wo_gate = _lin(ap + "wo_gate.weight")
                bd.gdp_wv = _lin(ap + "wv.weight")
                bd.gdp_wk = _lin(ap + "wk.weight")
                bd.gdp_wq = _lin(ap + "wq.weight")
                bd.gdp_w_beta = _lin(ap + "w_beta.weight")
                bd.gdp_w_decay = _lin(ap + "w_decay.weight")
                bd.gdp_wo = _lin(ap + "wo.weight")
                bd.gdp_v_conv1d = _raw_sl(ap + "v_conv1d.weight")
                bd.gdp_k_conv1d = _raw_sl(ap + "k_conv1d.weight")
                bd.gdp_q_conv1d = _raw_sl(ap + "q_conv1d.weight")
                bd.gdp_a_log = _p32_sl(ap + "decay.A_log")
                bd.gdp_dt_bias = _p32_sl(ap + "decay.dt_bias")
                bd.gdp_o_norm = _raw_sl(ap + "o_norm.weight")
            else:
                # shortcut_moe_gdp or shortcut_moe_attn
                bd.moe_read_logit = _p32_sl(p + "shortcut_moe_reader.read_logit")
                bd.moe_pre_norm_w = _raw_sl(p + "shortcut_moe_pre_norm.weight")
                bd.moe_router_biases = _p32_sl(p + "router_biases")
                bd.moe_latent_norm_w = _raw_sl(p + "routed_expert_norm.weight")
                bd.moe_gate = _lin(p + "gate.weight")
                bd.moe_down_proj = _lin(p + "routed_expert_down_proj.weight")
                bd.moe_up_proj = _lin(p + "routed_expert_up_proj.weight")
                bd.attn_read_logit = _p32_sl(p + "attention_connection.reader.read_logit")
                bd.attn_norm_w = _raw_sl(p + "attention_norm.weight")
                bd.attn_write_logit = _p32_sl(p + "attention_connection.writer.write_logit")
                bd.attn_ret_logit = _p32_sl(p + "attention_connection.writer.discount.retention_logit")
                ap = p + "attention."
                if spec.ltype == "shortcut_moe_gdp":
                    bd.gdp_wo_gate = _lin(ap + "wo_gate.weight")
                    bd.gdp_wv = _lin(ap + "wv.weight")
                    bd.gdp_wk = _lin(ap + "wk.weight")
                    bd.gdp_wq = _lin(ap + "wq.weight")
                    bd.gdp_w_beta = _lin(ap + "w_beta.weight")
                    bd.gdp_w_decay = _lin(ap + "w_decay.weight")
                    bd.gdp_wo = _lin(ap + "wo.weight")
                    bd.gdp_v_conv1d = _raw_sl(ap + "v_conv1d.weight")
                    bd.gdp_k_conv1d = _raw_sl(ap + "k_conv1d.weight")
                    bd.gdp_q_conv1d = _raw_sl(ap + "q_conv1d.weight")
                    bd.gdp_a_log = _p32_sl(ap + "decay.A_log")
                    bd.gdp_dt_bias = _p32_sl(ap + "decay.dt_bias")
                    bd.gdp_o_norm = _raw_sl(ap + "o_norm.weight")
                else:
                    bd.dsa_wq = _lin(ap + "wq.weight")
                    bd.dsa_wk = _lin(ap + "wk.weight")
                    bd.dsa_wv = _lin(ap + "wv.weight")
                    bd.dsa_wo = _lin(ap + "wo.weight")
                bd.ffn_read_logit = _p32_sl(p + "ffn_connection.reader.read_logit")
                bd.ffn_norm_w = _raw_sl(p + "ffn_norm.weight")
                bd.ffn_write_logit = _p32_sl(p + "ffn_connection.writer.write_logit")
                bd.ffn_ret_logit = _p32_sl(p + "ffn_connection.writer.discount.retention_logit")
                bd.shared_w1 = _lin(p + "shared_experts.w1.weight")
                bd.shared_w2 = _lin(p + "shared_experts.w2.weight")

        toc_arr = (Nc16ExpertTocEntry * len(self.archive.expert_toc))()
        for i, ed in enumerate(self.archive.expert_toc):
            toc_arr[i] = Nc16ExpertTocEntry(
                file_offset=int(ed.file_offset),
                slab_bytes=int(ed.slab_bytes),
                moe_idx=int(ed.moe_idx),
                expert_idx=int(ed.expert_idx),
            )

        init = Nc16DecodeInit()
        init.hal = self.hal._handle
        init.uring = self.archive.uring._handle
        init.cache = self.cache._handle
        init.rls = self.rls._handle
        init.kv_pager = self.kv_pager._handle
        init.suffix_trie = self.suffix_spec._handle if self.suffix_spec is not None else 0
        init.dense_buf = self.dense_buf.handle
        init.dense_host_ptr = self.dense_buf.host_ptr
        init.param_f32_buf = self._param_f32_buf.handle
        init.param_f32_host_ptr = self._param_f32_buf.host_ptr
        init.slab_pool_buf = self.slab_pool_buf.handle
        init.slab_pool_host_ptr = self.slab_pool_buf.host_ptr
        init.ws_buf = self._ws_buf.handle
        init.ws_host_ptr = self._ws_buf.host_ptr
        init.gdp_state_buf = self._gdp_state_buf.handle
        init.gdp_state_host_ptr = self._gdp_state_buf.host_ptr
        init.gdp_state_bytes = int(self._gdp_state_buf.nbytes)
        init.dsa_hot_kv_buf = self._dsa_hot_kv_buf.handle
        init.dsa_hot_kv_host_ptr = self._dsa_hot_kv_buf.host_ptr
        init.ablit_buf = self._ablit_buf.handle if self._ablit_buf is not None else 0
        init.vk_ws_buf = self._vk_ws_buf.handle if self._vk_ws_buf is not None else 0
        init.vk_ws_host_ptr = self._vk_ws_buf.host_ptr if self._vk_ws_buf is not None else 0
        init.vk_ws_bytes = int(self._vk_ws_buf.nbytes) if self._vk_ws_buf is not None else 0
        init.vk_max_k = int(self.vk_max_k) if self._vk_ws_buf is not None else 0
        init.archive_version = int(self.archive.version)

        init.slab_slot_bytes = int(self.slab_alloc.slot_bytes)
        if getattr(self, "_packed_slab_active", False):
            # #1035 packed mode: dense slot ids come from the packed plan, not
            # from pool_bytes // slot_bytes (the arena assigns spans dynamically).
            init.slab_num_slots = int(self._slab_total_slots)
            init.slab_packed_arena = 1
            init.slab_arena_granularity = int(self._packed_slab_granularity)
            # 512 B-granular spans are O_DIRECT-safe on 512 B LBA NVMe when the
            # underlying HAL pool supports direct IO.
            init.slab_direct_io_safe = (
                1
                if (
                    int(self._packed_slab_granularity) >= 512
                    and self.slab_pool_buf.is_direct_io_safe
                )
                else 0
            )
        else:
            init.slab_num_slots = int(self.slab_alloc.num_slots)
            init.slab_packed_arena = 0
            init.slab_arena_granularity = 0
            init.slab_direct_io_safe = 1 if self.slab_pool_buf.is_direct_io_safe else 0

        init.embed_offset = int(self.archive.hdr.embed_offset)
        init.embed_rows = int(self.archive.hdr.embed_rows)
        init.embed_cols = int(self.archive.hdr.embed_cols)
        init.embed_row_stride = int(self.archive.hdr.embed_row_stride)

        init.dim = self.cfg.dim
        init.vocab_size = self.cfg.vocab_size
        init.n_moe_layers = self.cfg.n_moe_layers
        init.n_experts = self.cfg.n_experts
        init.topk = self.cfg.topk
        init.expert_latent_dim = self.cfg.expert_latent_dim
        init.shared_hidden_dim = self.cfg.shared_hidden_dim
        init.dense_ffn_dim = self.cfg.dense_ffn_dim
        init.n_dsa_layers = self.cfg.n_dsa_layers
        init.dsa_topk = self.cfg.dsa_topk
        init.max_hot_kv_tokens = self.max_hot_kv_tokens
        init.cs_max_surv = 16384
        init.cs_n_shards = 256
        init.rms_eps = self.cfg.rms_eps
        init.clamp_relu2 = self.cfg.clamp_relu2
        init.route_scale = self.cfg.route_scale

        init.kvalues_mxfp4 = _p32_sl("__kvalues_mxfp4__")
        init.slot_id_zero = _p32_sl("__slot_id_zero__")
        if self.abliteration is not None:
            init.ablit_alpha = float(self.abliteration.alpha)
            init.ablit_tau = float(self.abliteration.tau)
            init.ablit_norm_preserve = 1 if self.abliteration.norm_preserve else 0

        for tid, (_buf, off) in self.lut_views.items():
            if 0 <= tid < NC16_DECODE_MAX_TABLES:
                init.lut_offs[tid] = int(off)
                init.lut_valid[tid] = 1

        for g in range(self.cfg.n_gdp_layers):
            go = self._gdp_offs[g]
            init.gdp_offs[g] = Nc16GdpStateOffs(
                s=Nc16BufSlice(int(go["S"][0]), int(go["S"][1])),
                cv=Nc16BufSlice(int(go["cv"][0]), int(go["cv"][1])),
                ck=Nc16BufSlice(int(go["ck"][0]), int(go["ck"][1])),
                cq=Nc16BufSlice(int(go["cq"][0]), int(go["cq"][1])),
            )

        k = self.kernels
        init.kernels = Nc16DecodeKernels(
            tans_bf16_gemv=k.get("nc16_tans_bf16_gemv", 0),
            tans_bf16_w2_zskip=k.get("nc16_tans_bf16_w2_zskip", 0),
            tans_bf16_w2_zskip_combine=k.get("nc16_tans_bf16_w2_zskip_combine", 0),
            tans_mxfp4_w1_act=k.get("nc16_tans_mxfp4_w1_act", 0),
            tans_mxfp4_w1_act_compact=k.get("nc16_tans_mxfp4_w1_act_compact", 0),
            tans_mxfp4_w2_zskip=k.get("nc16_tans_mxfp4_w2_zskip", 0),
            tans_mxfp4_w2_raw_zskip=k.get("nc16_tans_mxfp4_w2_raw_zskip", 0),
            tans_mxfp4_w2_raw_compact=k.get("nc16_tans_mxfp4_w2_raw_compact", 0),
            tans_mxfp4_w2_combine=k.get("nc16_tans_mxfp4_w2_combine", 0),
            read_streams_rmsnorm=k.get("nc16_read_streams_rmsnorm", 0),
            write_streams=k.get("nc16_write_streams", 0),
            rmsnorm_f32=k.get("nc16_rmsnorm_f32", 0),
            clamped_relu2=k.get("nc16_clamped_relu2", 0),
            vec_add_f32=k.get("nc16_vec_add_f32", 0),
            vec_add_write_streams=k.get("nc16_vec_add_write_streams", 0),
            gdp_step=k.get("nc16_gdp_step", 0),
            dsa_decode=k.get("nc16_dsa_decode", 0),
            dsa_kv_append_bf16=k.get("nc16_dsa_kv_append_bf16", 0),
            abliterate=k.get("nc16_abliterate", 0),
            lmh_cs_screen=k.get("nc16_lm_head_cs_screen", 0),
            lmh_cs_eval_tau=k.get("nc16_lm_head_cs_eval_tau", 0),
            lmh_cs_collect=k.get("nc16_lm_head_cs_collect", 0),
            lmh_cs_tans_eval_ids=k.get("nc16_lm_head_cs_tans_eval_ids", 0),
            tans_bf16_v5=k.get("nc16_tans_bf16_v5", 0),
            tans_bf16_v5_w64=k.get("nc16_tans_bf16_v5_w64", 0),
            tans_bf16_v5_build_ksplit=k.get("nc16_tans_bf16_v5_build_ksplit", 0),
            tans_bf16_v5_ksplit=k.get("nc16_tans_bf16_v5_ksplit", 0),
            tans_bf16_v5_ksplit_combine=k.get("nc16_tans_bf16_v5_ksplit_combine", 0),
            tans_e8m0_v5_decode=k.get("nc16_tans_e8m0_v5_decode", 0),
            tans_e8m0_v5_decode_batch=k.get("nc16_tans_e8m0_v5_decode_batch", 0),
            tans_mxfp4_v5_w1=k.get("nc16_tans_mxfp4_v5_w1", 0),
            tans_mxfp4_v5_w1_batch=k.get("nc16_tans_mxfp4_v5_w1_batch", 0),
            tans_mxfp4_v5_w2_zskip=k.get("nc16_tans_mxfp4_v5_w2_zskip", 0),
            tans_mxfp4_v5_w2_zskip_batch=k.get("nc16_tans_mxfp4_v5_w2_zskip_batch", 0),
            tans_mxfp4_v5_w2_rm=k.get("nc16_tans_mxfp4_v5_w2_rm", 0),
            tans_mxfp4_v5_w2_combine=k.get("nc16_tans_mxfp4_v5_w2_combine", 0),
            tans_mxfp4_v5_w2_combine_rmsnorm=k.get("nc16_tans_mxfp4_v5_w2_combine_rmsnorm", 0),
            pen_screen=k.get("nc16_penumbra_screen", 0),
            pen_screen_w=k.get("nc16_penumbra_screen_w", 0),
            pen_eval_tau=k.get("nc16_penumbra_eval_tau", 0),
            pen_collect=k.get("nc16_penumbra_collect", 0),
            pen_eval_ids=k.get("nc16_penumbra_eval_ids", 0),
            pen_fallback_scan=k.get("nc16_penumbra_fallback_scan", 0),
            pen_argmax=k.get("nc16_penumbra_argmax", 0),
            vk_bf16_k4=k.get("nc16_tans_bf16_verify_k4", 0),
            vk_bf16_k8=k.get("nc16_tans_bf16_verify_k8", 0),
            vk_bf16_k16=k.get("nc16_tans_bf16_verify_k16", 0),
            vk_bf16_w2_zskip_k4=k.get("nc16_tans_bf16_w2_zskip_verify_k4", 0),
            vk_bf16_w2_zskip_k8=k.get("nc16_tans_bf16_w2_zskip_verify_k8", 0),
            vk_mxfp4_w1=k.get("nc16_mxfp4_w1_verify_k", 0),
            vk_mxfp4_w2_raw=k.get("nc16_mxfp4_w2_raw_verify_k", 0),
            vk_lmh_screen_k4=k.get("nc16_lm_head_verify_k4_screen_q4", 0),
            vk_lmh_screen_k8=k.get("nc16_lm_head_verify_k8_screen_q4", 0),
            vk_lmh_screen_k16=k.get("nc16_lm_head_verify_k16_screen_q4", 0),
            vk_lmh_eval_tau=k.get("nc16_lm_head_verify_k_eval_tau", 0),
            vk_lmh_collect_union=k.get("nc16_lm_head_verify_k_collect_union", 0),
            vk_lmh_tans_eval_union=k.get("nc16_lm_head_verify_k_tans_eval_union", 0),
            vk_bf16_v5_k4=k.get("nc16_tans_bf16_v5_verify_k4", 0),
            vk_bf16_v5_k8=k.get("nc16_tans_bf16_v5_verify_k8", 0),
            vk_bf16_v5_k16=k.get("nc16_tans_bf16_v5_verify_k16", 0),
            vk_bf16_v5_ksplit_k4=k.get("nc16_tans_bf16_v5_verify_ksplit_k4", 0),
            vk_bf16_v5_ksplit_k8=k.get("nc16_tans_bf16_v5_verify_ksplit_k8", 0),
            vk_bf16_v5_ksplit_k16=k.get("nc16_tans_bf16_v5_verify_ksplit_k16", 0),
            vk_mxfp4_v5_w1=k.get("nc16_mxfp4_v5_w1_verify_k", 0),
            vk_mxfp4_v5_w1_batch=k.get("nc16_mxfp4_v5_w1_verify_k_batch", 0),
            vk_mxfp4_v5_w2_zskip=k.get("nc16_mxfp4_v5_w2_zskip_verify_k", 0),
            vk_mxfp4_v5_w2_zskip_batch=k.get("nc16_mxfp4_v5_w2_zskip_verify_k_batch", 0),
            k1_bf16_cr=k.get("nc16_k1_bf16_v5_cr", 0),
            k1_bf16_multi=k.get("nc16_k1_bf16_v5_multi", 0),
            k1_bf16_multi_ks=k.get("nc16_k1_bf16_v5_multi_ks", 0),
            k1_bf16_ksplit=k.get("nc16_k1_bf16_v5_ksplit", 0),
            k1_ksplit_combine=k.get("nc16_k1_ksplit_combine", 0),
            k1_bf16_w2_zskip=k.get("nc16_k1_bf16_v5_w2_zskip", 0),
            k1_e8m0_batch=k.get("nc16_k1_e8m0_v5_batch", 0),
            k1_mxfp4_w1_batch=k.get("nc16_k1_mxfp4_v5_w1_batch", 0),
            k1_mxfp4_w2_zskip_batch=k.get("nc16_k1_mxfp4_v5_w2_zskip_batch", 0),
            k1_w2_combine_rmsnorm=k.get("nc16_k1_w2_combine_rmsnorm", 0),
            k1_hc_read_norm=k.get("nc16_k1_hc_read_norm", 0),
            k1_hc_read_norm_dual=k.get("nc16_k1_hc_read_norm_dual", 0),
            k1_gdp_step_fast=k.get("nc16_k1_gdp_step_fast", 0),
            k1_gdp_step_fast_gated=k.get("nc16_k1_gdp_step_fast_gated", 0),
            k1_gpu_route_top10=k.get("nc16_k1_gpu_route_top10", 0),
            k1_dsa_decode_coop=k.get("nc16_k1_dsa_decode_coop", 0),
            dsa_kv_append_bf16_dyn=k.get("nc16_dsa_kv_append_bf16_dyn", 0),
            k1_dsa_decode_coop_dyn=k.get("nc16_k1_dsa_decode_coop_dyn", 0),
            sfc_bf16_shk2_gemv=k.get("sfc_bf16_shk2_gemv", 0),
            sfc_mx4_huf_pair_w1=k.get("sfc_mx4_huf_pair_w1", 0),
            sfc_mx4_huf_pair_w2_zskip=k.get("sfc_mx4_huf_pair_w2_zskip", 0),
            sfc_mx4_huf_pair_w2_rm=k.get("sfc_mx4_huf_pair_w2_rm", 0),
            nc16_dwz48_w2_zskip=k.get("nc16_dwz48_w2_zskip", 0),
            nc16_v6_transpose_w2_scales=k.get("nc16_v6_transpose_w2_scales", 0),
            tap_copy=k.get("nc16_tap_copy", 0),
            abliterate_v2=k.get("nc16_abliterate_v2", 0),
            v6_shk2_multi=k.get("nc16_v6_shk2_multi", 0),
            v6_shk2_ksplit=k.get("nc16_v6_shk2_ksplit", 0),
            k1_huf_pair_w1_batch=k.get("nc16_k1_huf_pair_w1_batch", 0),
            k1_huf_pair_w2_zskip_batch=k.get("nc16_k1_huf_pair_w2_zskip_batch", 0),
            v7_shk2_multi_b128=k.get("nc16_v7_shk2_multi_b128", 0),
            v7_shk2_ksplit_b128=k.get("nc16_v7_shk2_ksplit_b128", 0),
            v7_huf_pair_w1_b128=k.get("nc16_v7_huf_pair_w1_b128", 0),
            v7_huf_pair_w2_zskip_b128=k.get("nc16_v7_huf_pair_w2_zskip_b128", 0),
            v7_shk2_verify_k4_b128=k.get("nc16_v7_shk2_verify_k4_b128", 0),
            v7_shk2_verify_k8_b128=k.get("nc16_v7_shk2_verify_k8_b128", 0),
            v7_shk2_verify_k16_b128=k.get("nc16_v7_shk2_verify_k16_b128", 0),
            vk_v6_shk2_k4=k.get("nc16_v6_shk2_verify_k4", 0),
            vk_v6_shk2_k8=k.get("nc16_v6_shk2_verify_k8", 0),
            vk_v6_shk2_k16=k.get("nc16_v6_shk2_verify_k16", 0),
            vk_v6_dwz48_w2_zskip=k.get("nc16_v6_dwz48_w2_zskip_verify_k", 0),
            vk_v6_huf_pair_w1_batch=k.get("nc16_v6_huf_pair_w1_verify_k_batch", 0),
            vk_v6_huf_pair_w2_zskip_batch=k.get("nc16_v6_huf_pair_w2_zskip_verify_k_batch", 0),
            vk_v6_shk2_multi_k4=k.get("nc16_v6_shk2_multi_vk4", 0),
            vk_v6_shk2_multi_k8=k.get("nc16_v6_shk2_multi_vk8", 0),
            vk_v6_shk2_multi_k16=k.get("nc16_v6_shk2_multi_vk16", 0),
            vk_v6_shk2_ksplit_k4=k.get("nc16_v6_shk2_ksplit_vk4", 0),
            vk_v6_shk2_ksplit_k8=k.get("nc16_v6_shk2_ksplit_vk8", 0),
            vk_v6_shk2_ksplit_k16=k.get("nc16_v6_shk2_ksplit_vk16", 0),
            vk_v6_pen_screen_w_k4=k.get("nc16_v6_pen_screen_w_k4", 0),
            vk_v6_pen_screen_w_k8=k.get("nc16_v6_pen_screen_w_k8", 0),
            vk_v6_pen_screen_w_k16=k.get("nc16_v6_pen_screen_w_k16", 0),
            vk_v6_ksplit_combine=k.get("nc16_v6_ksplit_combine_vk", 0),
            vk_v6_hc_read_norm=k.get("nc16_v6_hc_read_norm_vk", 0),
            vk_v6_w2_combine_rmsnorm=k.get("nc16_v6_w2_combine_rmsnorm_vk", 0),
            vk_v6_vec_add_write_streams=k.get("nc16_v6_vec_add_write_streams_vk", 0),
            vk_v6_write_streams=k.get("nc16_v6_write_streams_vk", 0),
            vk_v6_gpu_route_bucket=k.get("nc16_v6_vk_gpu_route_bucket", 0),
            vk_v6_dwz48_vk_fast=k.get("nc16_v6_dwz48_w2_zskip_vk_fast", 0),
            vk_v6_dwz48_vk8=k.get("nc16_v6_dwz48_w2_zskip_vk8", 0),
            vk_v6_dwz48_vk4=k.get("nc16_v6_dwz48_w2_zskip_vk4", 0),
            vk_v6_gdp_step=k.get("nc16_v6_gdp_step_vk", 0),
            vk_v6_copy_vec4=k.get("nc16_v6_copy_vec4_vk", 0),
            vk_v6_transpose_x=k.get("nc16_v6_transpose_x_vk", 0),
            v7_shk2_ksplit_fused_b128=k.get("nc16_v7_shk2_ksplit_fused_b128", 0),
            v7_shk2_multi_vk4_b128=k.get("nc16_v7_shk2_multi_vk4_b128", 0),
            v7_shk2_multi_vk8_b128=k.get("nc16_v7_shk2_multi_vk8_b128", 0),
            v7_shk2_multi_vk16_b128=k.get("nc16_v7_shk2_multi_vk16_b128", 0),
            v7_shk2_ksplit_vk4_b128=k.get("nc16_v7_shk2_ksplit_vk4_b128", 0),
            v7_shk2_ksplit_vk8_b128=k.get("nc16_v7_shk2_ksplit_vk8_b128", 0),
            v7_shk2_ksplit_vk16_b128=k.get("nc16_v7_shk2_ksplit_vk16_b128", 0),
            v7_huf_pair_w1_vk_b128=k.get("nc16_v7_huf_pair_w1_vk_b128", 0),
            v7_huf_pair_w2_zskip_g16_b128=k.get("nc16_v7_huf_pair_w2_zskip_g16_b128", 0),
            v7_shk2_ksplit_fused_vk4_b128=k.get("nc16_v7_shk2_ksplit_fused_vk4_b128", 0),
            v7_shk2_ksplit_fused_vk8_b128=k.get("nc16_v7_shk2_ksplit_fused_vk8_b128", 0),
            v7_shk2_ksplit_fused_vk16_b128=k.get("nc16_v7_shk2_ksplit_fused_vk16_b128", 0),
            vk_hc_read_norm_dual=k.get("nc16_vk_hc_read_norm_dual", 0),
            vk_hc_read_norm_xt=k.get("nc16_vk_hc_read_norm_xt", 0),
            vk_w2_combine_rmsnorm_xt=k.get("nc16_vk_w2_combine_rmsnorm_xt", 0),
            vk_gdp_step_xt=k.get("nc16_vk_gdp_step_xt", 0),
            vk_dsa_kv_append=k.get("nc16_vk_dsa_kv_append", 0),
            vk_dsa_decode_causal=k.get("nc16_vk_dsa_decode_causal", 0),
        )

        init.ws = Nc16WsLayout(
            streams=_ws_sl("streams"),
            x_norm=_ws_sl("x_norm"),
            routed_in=_ws_sl("routed_in"),
            router_logits=_ws_sl("router_logits"),
            h_lat=_ws_sl("h_lat"),
            h_act=_ws_sl("h_act"),
            chunk_cnt=_ws_sl("chunk_cnt"),
            chunk_col=_ws_sl("chunk_col"),
            chunk_val=_ws_sl("chunk_val"),
            top_w=_ws_sl("top_w"),
            w1_desc=_ws_sl("w1_desc"),
            w2_desc=_ws_sl("w2_desc"),
            slot_out=_ws_sl("slot_out"),
            routed_sum=_ws_sl("routed_sum"),
            routed_norm=_ws_sl("routed_norm"),
            routed_out=_ws_sl("routed_out"),
            shared_in=_ws_sl("shared_in"),
            shared_z=_ws_sl("shared_z"),
            shared_a=_ws_sl("shared_a"),
            shared_out=_ws_sl("shared_out"),
            mlp_z=_ws_sl("mlp_z"),
            mlp_a=_ws_sl("mlp_a"),
            zskip_partial=_ws_sl("zskip_partial"),
            upd=_ws_sl("upd"),
            gdp_gate=_ws_sl("gdp_gate"),
            gdp_v=_ws_sl("gdp_v"),
            gdp_k=_ws_sl("gdp_k"),
            gdp_q=_ws_sl("gdp_q"),
            gdp_beta=_ws_sl("gdp_beta"),
            gdp_decay=_ws_sl("gdp_decay"),
            gdp_y=_ws_sl("gdp_y"),
            dsa_q=_ws_sl("dsa_q"),
            dsa_k=_ws_sl("dsa_k"),
            dsa_v=_ws_sl("dsa_v"),
            dsa_o=_ws_sl("dsa_o"),
            dsa_k_ctx=_ws_sl("dsa_k_ctx"),
            dsa_v_ctx=_ws_sl("dsa_v_ctx"),
            logits=_ws_sl("logits"),
            cs_shard_ids=_ws_sl("cs_shard_ids"),
            cs_shard_q=_ws_sl("cs_shard_q"),
            cs_shard_logits=_ws_sl("cs_shard_logits"),
            cs_tau=_ws_sl("cs_tau"),
            cs_surv_cnt=_ws_sl("cs_surv_cnt"),
            cs_overflow=_ws_sl("cs_overflow"),
            cs_surv_ids=_ws_sl("cs_surv_ids"),
            cs_surv_logits=_ws_sl("cs_surv_logits"),
            v5_sc_desc=_ws_sl("v5_sc_desc"),
            v5_w1_scales=_ws_sl("v5_w1_scales"),
            v5_w2_scales=_ws_sl("v5_w2_scales"),
            v5_alive_idx=_ws_sl("v5_alive_idx"),
            pen_fb_ids=_ws_sl("pen_fb_ids"),
            pen_fb_logits=_ws_sl("pen_fb_logits"),
            pen_out_id=_ws_sl("pen_out_id"),
            pen_out_logit=_ws_sl("pen_out_logit"),
            pen_full_ids=_ws_sl("pen_full_ids"),
            pen_full_cnt=_ws_sl("pen_full_cnt"),
            k1_ks_partial=_ws_sl("k1_ks_partial"),
            k1_ks_partial2=_ws_sl("k1_ks_partial2"),
            k1_ks_partial3=_ws_sl("k1_ks_partial3"),
            k1_spec_routed_in=_ws_sl("k1_spec_routed_in"),
            k1_spec_router_logits=_ws_sl("k1_spec_router_logits"),
            k1_gdp_multi_y=_ws_sl("k1_gdp_multi_y"),
            k1_dsa_multi_y=_ws_sl("k1_dsa_multi_y"),
            k1_dsa_po=_ws_sl("k1_dsa_po"),
            k1_dsa_ml=_ws_sl("k1_dsa_ml"),
            k1_dsa_done=_ws_sl("k1_dsa_done"),
            k1_e8_desc=_ws_sl("k1_e8_desc"),
            k1_w1_desc=_ws_sl("k1_w1_desc"),
            k1_w2_desc=_ws_sl("k1_w2_desc"),
            v6_top_ids=_ws_sl("v6_top_ids"),
            v6_top_w=_ws_sl("v6_top_w"),
            v6_huf_desc=_ws_sl("v6_huf_desc"),
            v6_w2_xpose=_ws_sl("v6_w2_xpose"),
            v6_alive_idx=_ws_sl("v6_alive_idx"),
            v6_huf_desc_w2=_ws_sl("v6_huf_desc_w2"),
        )

        init.blocks = blocks_arr
        init.n_blocks = len(self.schedule)
        init.expert_toc = toc_arr
        init.n_expert_items = len(self.archive.expert_toc)
        init.final_read_logit = _p32_sl("wide_residual_readout.read_logit")
        init.final_norm_w = _raw_sl("norm.weight")
        out_td = self.archive.dense_toc["output.weight"]
        if "output.weight" in self.dense_views:
            init.output_weight = _lin("output.weight")
        else:
            init.output_weight = Nc16DenseLinDesc(
                n_out=int(out_td.shape[0]),
                k_in=int(out_td.shape[1]),
                codec=int(out_td.codec),
                table_id=int(out_td.table_id),
                flags=int(out_td.flags),
                reserved0=int(out_td.reserved0),
                pad0=0,
                s0_off=0,
                s0_len=0,
                s1_off=0,
                s1_len=0,
                s2_off=0,
                s2_len=0,
            )
        init.output_weight_crc32 = int(out_td.crc32)
        init.dense_buf_bytes = int(self.dense_buf.nbytes)
        init.slab_pool_bytes = int(self.slab_pool_buf.nbytes)
        init.enable_k1_megakernels = 1 if self._k1_active else 0
        init.enable_spec_prefetch = 1 if self.enable_spec_prefetch else 0
        init.spec_prefetch_max_per_layer = int(self.spec_prefetch_max_per_layer)
        init.spec_prefetch_min_score = float(self.spec_prefetch_min_score)
        for ci in range(3):
            init.slab_class_counts[ci] = int(self._slab_class_counts[ci])
            init.slab_class_cache_caps[ci] = int(self._slab_class_cache_caps[ci])
            init.slab_class_slot_bytes[ci] = int(self._slab_class_slot_bytes[ci])
        init.tap_capture_enabled = 1 if self.tap_capture else 0

        self.decode_step = DecodeStepBridge(init, max_surv=16384)
        if self.gdp_spec_ring is not None and getattr(self.gdp_spec_ring, "_handle", None):
            self.decode_step.attach_gdp_spec_ring(self.gdp_spec_ring._handle)
        omni_handle = 0
        if self.draft_minmax is not None and self.draft_minmax.omni_handle:
            omni_handle = int(self.draft_minmax.omni_handle)
        elif self.omni_suffix is not None and getattr(self.omni_suffix, "_handle", None):
            omni_handle = int(self.omni_suffix._handle)
        if omni_handle:
            self.decode_step.attach_omni_suffix(omni_handle)
            if self.draft_mode == "hybrid_dflash2":
                self.decode_step.enable_dflash_taps(True)

        if self._exclude_output_weight_from_dense and self._penumbra_path is not None:
            if self._penumbra_buf is None:
                self._penumbra_buf = self.hal.alloc_buffer(
                    self._penumbra_hal_bytes, min_alignment=NC16_PAGE_ALIGN
                )
            self.decode_step.init_penumbra_lm_head(self._penumbra_buf, self._penumbra_path)
        elif self.enable_lm_head_cs and "output.weight" in self.dense_views:
            out_v = self.dense_views["output.weight"]
            v_dim, k_dim = int(out_v.shape[0]), int(out_v.shape[1])
            n_blk = k_dim // 128
            n_grp = (v_dim + 63) // 64
            nib_b = n_grp * n_blk * 4 * 64 * 16
            sc_b = n_grp * n_blk * 64 * 2
            rad_b = v_dim * 4
            cs_total = align_up(
                align_up(align_up(nib_b, NC16_PAGE_ALIGN) + sc_b, NC16_PAGE_ALIGN) + rad_b,
                NC16_PAGE_ALIGN,
            )
            self._cs_buf = self.hal.alloc_buffer(cs_total, min_alignment=NC16_PAGE_ALIGN)
            cache_p = self.cs_index_path
            if cache_p is None:
                default_p = Path(str(self.archive.path) + ".lmh_cs")
                if os.access(default_p.parent, os.W_OK):
                    cache_p = default_p
                else:
                    cache_p = self.state_dir / "lmh_cs.bin"
            self.decode_step.init_lm_head_cs(self._cs_buf, cache_p)

        if self._k1_active:
            aux_bytes, _zs_bytes = self.decode_step.estimate_k1_bytes(self._k1_zskip_path)
            self._k1_aux_buf = self.hal.alloc_buffer(
                max(4096, aux_bytes), min_alignment=NC16_PAGE_ALIGN
            )
            self.decode_step.init_k1_fast_path(
                self._k1_aux_buf,
                self._k1_zskip_buf,
                self._k1_zskip_path,
            )
            if self._k1_shk2_buf is not None and self._k1_shk2_path is not None:
                self.decode_step.init_k1_shk2(self._k1_shk2_buf, self._k1_shk2_path)

        # Optional live K=1 Crystal-Ball hook (default OFF; opt in with
        # NC16_CB_LIVE=guidance|plan). When enabled and no explicit bin path
        # was given, auto-detect the turnkey export next to the archive.
        cb_live = os.environ.get("NC16_CB_LIVE", "").strip().lower()
        if cb_live in ("guidance", "plan") and self.decode_step is not None:
            archive_path = (
                Path(self.archive.path) if getattr(self, "archive", None) is not None else None
            )
            if self.crystalball_head is None and self.crystalball_bin_path is None and archive_path is not None:
                for cand in (
                    archive_path.parent / "crystalball_r256_int8.bin",
                    REPO_ROOT / "models" / "crystalball_r256_int8.bin",
                ):
                    if cand.is_file():
                        try:
                            from .crystalball_head import CrystalBallHead
                            self.crystalball_head = CrystalBallHead.load_optional(cand)
                            self.crystalball_bin_path = cand
                        except Exception as exc:
                            print(f"[engine] crystalball head load failed: {exc}",
                                  file=sys.stderr)
                        break
            if (
                self.crystalball_head is not None
                and getattr(self.crystalball_head, "enabled", False)
                and hasattr(self.decode_step, "read_final_h_f32")
                and hasattr(self.decode_step, "set_eviction_guidance")
            ):
                self._cb_live_mode = cb_live
                self._cb_live_stats = {
                    "calls": 0, "head_us": 0, "plan_items": 0,
                    "staged": 0, "pumped": 0, "guidance_updates": 0, "errors": 0,
                }
                self.decode_step.crystalball_hook = self._live_crystalball_hook

    # -----------------------------------------------------------------------
    # State reset & 15.1 MiB GDP prefix checkpoint save / restore
    # -----------------------------------------------------------------------

    def reset_state(self) -> None:
        self.seq_len = 0
        self.token_history.clear()
        if self._dsa_hot_k.size:
            self._dsa_hot_k.fill(0.0)
            self._dsa_hot_v.fill(0.0)
            self._dsa_idx_k.fill(0.0)
        if self._dsa_hot_kv_buf is not None:
            self._dsa_hot_kv_buf.u8()[:] = 0
        if self.kv_pager is not None:
            self.kv_pager.reset_indexer()
        if self._gdp_state_buf is not None:
            self._gdp_state_buf.u8()[:] = 0
        if self._ws_buf is not None:
            off, sz = self._ws["streams"]
            self._ws_buf.u8(off, sz)[:] = 0
        if self.decode_step is not None:
            self.decode_step.reset_state()
        self._cpu_streams.fill(0.0)
        self._cpu_gdp_S.fill(0.0)
        self._cpu_gdp_conv_v.fill(0.0)
        self._cpu_gdp_conv_k.fill(0.0)
        self._cpu_gdp_conv_q.fill(0.0)

    def serialize_gdp_checkpoint_bytes(self) -> bytes:
        """Packs all 32 GDP recurrent states + conv states into exact 15.09 MiB (~15.1 MiB) BF16."""
        chunks: List[np.ndarray] = []
        if self.backend == "loom_gpu" and self._gdp_state_buf is not None:
            for g in range(self.cfg.n_gdp_layers):
                for key in ("S", "cv", "ck", "cq"):
                    off, sz = self._gdp_offs[g][key]
                    f32 = self._gdp_state_buf.f32(off, sz // 4)
                    chunks.append(_f32_to_bf16_u16(f32))
        else:
            for g in range(self.cfg.n_gdp_layers):
                chunks.append(_f32_to_bf16_u16(self._cpu_gdp_S[g].ravel()))
                chunks.append(_f32_to_bf16_u16(self._cpu_gdp_conv_v[g].ravel()))
                chunks.append(_f32_to_bf16_u16(self._cpu_gdp_conv_k[g].ravel()))
                chunks.append(_f32_to_bf16_u16(self._cpu_gdp_conv_q[g].ravel()))
        packed = np.concatenate(chunks).view(np.uint8)
        assert packed.nbytes == self.cfg.gdp_ckpt_state_bytes, (
            f"GDP ckpt bytes {packed.nbytes} != expected {self.cfg.gdp_ckpt_state_bytes}"
        )
        return packed.tobytes()

    def restore_gdp_checkpoint_bytes(self, blob: bytes | np.ndarray) -> None:
        u16 = np.frombuffer(blob, dtype=np.uint16)
        assert u16.nbytes == self.cfg.gdp_ckpt_state_bytes
        pos = 0
        s_n = 24 * 128 * 64
        cv_n = 24 * 3 * 64 * 3
        ck_n = 24 * 3 * 128 * 3
        cq_n = 24 * 128 * 3
        if self.backend == "loom_gpu" and self._gdp_state_buf is not None:
            for g in range(self.cfg.n_gdp_layers):
                for key, cnt in (("S", s_n), ("cv", cv_n), ("ck", ck_n), ("cq", cq_n)):
                    off, _ = self._gdp_offs[g][key]
                    self._gdp_state_buf.f32(off, cnt)[:] = (
                        u16[pos : pos + cnt].astype(np.uint32) << 16
                    ).view(np.float32)
                    pos += cnt
        else:
            for g in range(self.cfg.n_gdp_layers):
                self._cpu_gdp_S[g] = (u16[pos : pos + s_n].astype(np.uint32) << 16).view(np.float32).reshape(24, 128, 64)
                pos += s_n
                self._cpu_gdp_conv_v[g] = (u16[pos : pos + cv_n].astype(np.uint32) << 16).view(np.float32).reshape(24, 3, 64, 3)
                pos += cv_n
                self._cpu_gdp_conv_k[g] = (u16[pos : pos + ck_n].astype(np.uint32) << 16).view(np.float32).reshape(24, 3, 128, 3)
                pos += ck_n
                self._cpu_gdp_conv_q[g] = (u16[pos : pos + cq_n].astype(np.uint32) << 16).view(np.float32).reshape(24, 128, 3)
                pos += cq_n

    def serialize_gdp_state_fp32_bytes(self) -> bytes:
        """Packs all 32 GDP recurrent states + conv states in bit-exact FP32 (30.19 MiB, #886)."""
        chunks: List[np.ndarray] = []
        if self.backend == "loom_gpu" and self._gdp_state_buf is not None:
            for g in range(self.cfg.n_gdp_layers):
                for key in ("S", "cv", "ck", "cq"):
                    off, sz = self._gdp_offs[g][key]
                    chunks.append(self._gdp_state_buf.f32(off, sz // 4).copy())
        else:
            for g in range(self.cfg.n_gdp_layers):
                chunks.append(self._cpu_gdp_S[g].astype(np.float32, copy=False).ravel())
                chunks.append(self._cpu_gdp_conv_v[g].astype(np.float32, copy=False).ravel())
                chunks.append(self._cpu_gdp_conv_k[g].astype(np.float32, copy=False).ravel())
                chunks.append(self._cpu_gdp_conv_q[g].astype(np.float32, copy=False).ravel())
        packed = np.concatenate(chunks).view(np.uint8)
        assert packed.nbytes == GDP_FP32_BYTES, (
            f"FP32 GDP bytes {packed.nbytes} != expected {GDP_FP32_BYTES}"
        )
        return packed.tobytes()

    def restore_gdp_state_fp32_bytes(self, blob: bytes | np.ndarray) -> None:
        f32 = np.frombuffer(blob, dtype=np.float32)
        assert f32.nbytes == GDP_FP32_BYTES
        pos = 0
        s_n = 24 * 128 * 64
        cv_n = 24 * 3 * 64 * 3
        ck_n = 24 * 3 * 128 * 3
        cq_n = 24 * 128 * 3
        if self.backend == "loom_gpu" and self._gdp_state_buf is not None:
            for g in range(self.cfg.n_gdp_layers):
                for key, cnt in (("S", s_n), ("cv", cv_n), ("ck", ck_n), ("cq", cq_n)):
                    off, _ = self._gdp_offs[g][key]
                    self._gdp_state_buf.f32(off, cnt)[:] = f32[pos : pos + cnt]
                    pos += cnt
        else:
            for g in range(self.cfg.n_gdp_layers):
                self._cpu_gdp_S[g] = f32[pos : pos + s_n].reshape(24, 128, 64)
                pos += s_n
                self._cpu_gdp_conv_v[g] = f32[pos : pos + cv_n].reshape(24, 3, 64, 3)
                pos += cv_n
                self._cpu_gdp_conv_k[g] = f32[pos : pos + ck_n].reshape(24, 3, 128, 3)
                pos += ck_n
                self._cpu_gdp_conv_q[g] = f32[pos : pos + cq_n].reshape(24, 128, 3)
                pos += cq_n

    def save_warm_prefix_checkpoint(
        self,
        token_ids: Sequence[int],
        gdp_fp32_override: Optional[bytes] = None,
        dsa_kv_fp8_override: Optional[np.ndarray] = None,
    ) -> int:
        """Saves 0-ULP FP32 GDP state + full 8-layer DSA KV pages into ExactRadixStateCache (#886)."""
        if self.radix_cache is None or len(token_ids) < 128:
            return 0
        n_tok = (len(token_ids) // 128) * 128
        if n_tok <= 0:
            return 0
        gdp_fp32 = (
            gdp_fp32_override
            if gdp_fp32_override is not None
            else self.serialize_gdp_state_fp32_bytes()
        )
        tpp = self.cfg.dsa_kv_tokens_per_page  # 64
        bpt = self.cfg.dsa_kv_bytes_per_tok_per_layer  # 512
        n_pages = n_tok // tpp
        handles = []
        # Save exact hot FP32/BF16 DSA KV window (when n_tok <= max_hot_kv_tokens) in dsa_hot_tail_kv
        # AND persist paged FP8 DSA KV pages via radix_cache.write_kv_page!
        hot_tail_chunks: List[np.ndarray] = []
        idx_tail_chunks: List[np.ndarray] = []
        use_fp8_ovr = (
            dsa_kv_fp8_override is not None
            and dsa_kv_fp8_override.ndim == 3
            and dsa_kv_fp8_override.shape[0] == self.cfg.n_dsa_layers
            and dsa_kv_fp8_override.shape[1] >= n_tok
            and dsa_kv_fp8_override.shape[2] == bpt
        )
        for d in range(self.cfg.n_dsa_layers):
            hot_start = max(0, n_tok - self.max_hot_kv_tokens)
            for p_idx in range(n_pages):
                tok0 = p_idx * tpp
                if use_fp8_ovr:
                    page_u8 = np.ascontiguousarray(
                        dsa_kv_fp8_override[d, tok0 : tok0 + tpp], dtype=np.uint8
                    )
                elif tok0 < hot_start and self.kv_pager is not None:
                    page_u8 = np.ascontiguousarray(
                        self.kv_pager.gather_tokens(
                            d, np.arange(tok0, tok0 + tpp, dtype=np.uint32)
                        ),
                        dtype=np.uint8,
                    )
                else:
                    page_u8 = np.zeros((tpp, bpt), dtype=np.uint8)
                    slots = np.arange(tok0, tok0 + tpp, dtype=np.int64) % self.max_hot_kv_tokens
                    hk, hv = self._read_hot_dsa_kv_slots(d, slots)
                    for j in range(tpp):
                        page_u8[j] = _fp8_e4m3_pack_kv(hk[j], hv[j])
                handles.append(self.radix_cache.write_kv_page(d, p_idx, tpp, page_u8))
            # Only read hot_tail_chunks from the circular _dsa_hot_kv_buf when
            # the full prompt fits without wrap-around; for len(token_ids) >
            # max_hot_kv_tokens (e.g. 2100-tok Vibe prompt with n_tok=2048),
            # slots 0..(len-max_hot-1) were already overwritten by the tail!
            if len(token_ids) <= self.max_hot_kv_tokens and n_tok <= self.max_hot_kv_tokens:
                slots_all = np.arange(n_tok, dtype=np.int64)
                hk_all, hv_all = self._read_hot_dsa_kv_slots(d, slots_all)
                hot_tail_chunks.append(np.ascontiguousarray(hk_all, dtype=np.float32).view(np.uint8).ravel())
                hot_tail_chunks.append(np.ascontiguousarray(hv_all, dtype=np.float32).view(np.uint8).ravel())
                if self._dsa_idx_k.size:
                    idx_tail_chunks.append(
                        np.ascontiguousarray(self._dsa_idx_k[d, :n_tok], dtype=np.float32).view(np.uint8).ravel()
                    )
        hot_tail_bytes = np.concatenate(hot_tail_chunks).tobytes() if hot_tail_chunks else None
        idx_tail_bytes = np.concatenate(idx_tail_chunks).tobytes() if idx_tail_chunks else None
        return self.radix_cache.save_checkpoint(
            token_ids[:n_tok],
            gdp_fp32,
            handles,
            gdp_precision=GDP_PRECISION_FP32_EXACT,
            dsa_hot_tail_kv=hot_tail_bytes,
            indexer_tail=idx_tail_bytes,
        )

    def try_restore_warm_prefix_checkpoint(self, token_ids: Sequence[int]) -> int:
        """Restores 0-ULP FP32 GDP state + full 8-layer DSA KV pages from ExactRadixStateCache (#886)."""
        if self.radix_cache is None or len(token_ids) < 128:
            return 0
        m = self.radix_cache.match_prefix(token_ids)
        if not m.found or m.matched_tokens <= 0:
            return 0
        restored = self.radix_cache.restore(m)
        if restored.gdp_precision == GDP_PRECISION_FP32_EXACT and len(restored.gdp_state) == GDP_FP32_BYTES:
            self.restore_gdp_state_fp32_bytes(restored.gdp_state)
        else:
            self.restore_gdp_checkpoint_bytes(restored.gdp_state)

        n_tok = int(m.matched_tokens)
        tpp = self.cfg.dsa_kv_tokens_per_page
        # 1. Rehydrate paged FP8 KV into SsdKvPager (and hot window if no FP32 hot tail)
        if restored.dsa_handles:
            pages_u8 = self.radix_cache.rehydrate_kv_pages(restored.dsa_handles)
            hot_min_tp = max(0, n_tok - self.max_hot_kv_tokens)
            need_fp8_hot = (restored.dsa_hot_tail_kv is None or len(restored.dsa_hot_tail_kv) == 0)
            for idx_h, h in enumerate(restored.dsa_handles):
                pg = pages_u8[idx_h].reshape(tpp, self.cfg.dsa_kv_bytes_per_tok_per_layer)
                base_tp = int(h.page_index) * tpp
                for j in range(int(h.valid_tokens)):
                    tp = base_tp + j
                    self.kv_pager.append_token(int(h.layer_id), tp, pg[j])
                    if need_fp8_hot and tp >= hot_min_tp:
                        k_f32, v_f32 = _fp8_e4m3_unpack_kv(pg[j])
                        self._write_hot_dsa_kv(int(h.layer_id), tp % self.max_hot_kv_tokens, k_f32, v_f32)

        # 2. If exact FP32 hot tail was saved, restore 0-ULP bit-exact FP32 hot DSA KV directly!
        expected_hot_bytes = self.cfg.n_dsa_layers * 2 * n_tok * self.cfg.dsa_head_dim * 4
        if restored.dsa_hot_tail_kv is not None and len(restored.dsa_hot_tail_kv) == expected_hot_bytes:
            f32_all = np.frombuffer(restored.dsa_hot_tail_kv, dtype=np.float32).reshape(
                self.cfg.n_dsa_layers, 2, n_tok, self.cfg.dsa_head_dim
            )
            for d in range(self.cfg.n_dsa_layers):
                for tp in range(n_tok):
                    self._write_hot_dsa_kv(d, tp % self.max_hot_kv_tokens, f32_all[d, 0, tp], f32_all[d, 1, tp])
        expected_idx_bytes = self.cfg.n_dsa_layers * n_tok * self.cfg.dsa_idx_dim * 4
        if (
            self._dsa_idx_k.size
            and restored.indexer_tail is not None
            and len(restored.indexer_tail) == expected_idx_bytes
        ):
            idx_all = np.frombuffer(restored.indexer_tail, dtype=np.float32).reshape(
                self.cfg.n_dsa_layers, n_tok, self.cfg.dsa_idx_dim
            )
            self._dsa_idx_k[:, :n_tok] = idx_all

        self.seq_len = n_tok
        self.token_history = list(token_ids[:n_tok])
        return n_tok

    def warm_prefill_stats(self) -> dict:
        return {
            "enabled": self.enable_warm_prefill,
            "radix_cache": self.radix_cache.stats() if self.radix_cache is not None else {},
            "warm_engine_open": self.warm_prefill_engine is not None,
            "staging_ring_mib": round(
                self.warm_prefill_engine.staging_ring_bytes / (1024.0 * 1024.0), 2
            )
            if self.warm_prefill_engine is not None
            else 0.0,
            "fixed_buffers_registered": bool(
                self.warm_prefill_engine.fixed_buffers_registered
            )
            if self.warm_prefill_engine is not None
            else False,
        }

    def save_prefix_checkpoint(self, token_ids: Sequence[int]) -> None:
        gdp_bytes = self.serialize_gdp_checkpoint_bytes()
        self.ckpt_store.save(token_ids, gdp_bytes)
        if self.radix_cache is not None and len(token_ids) >= 128:
            self.save_warm_prefix_checkpoint(token_ids)

    def try_restore_prefix_checkpoint(self, token_ids: Sequence[int]) -> int:
        if self.radix_cache is not None and len(token_ids) >= 128:
            matched = self.try_restore_warm_prefix_checkpoint(token_ids)
            if matched > 0:
                return matched
        meta = self.ckpt_store.match(token_ids)
        if meta is None:
            return 0
        gdp_u8, _ = self.ckpt_store.restore(token_ids, meta["gdp_bytes"], meta["idx_bytes"])
        self.restore_gdp_checkpoint_bytes(gdp_u8)
        self.seq_len = int(meta["token_count"])
        self.token_history = list(token_ids[: self.seq_len])
        return self.seq_len

    # -----------------------------------------------------------------------
    # Loom GPU low-level dispatch helpers
    # -----------------------------------------------------------------------

    def _ws_bind(self, name: str) -> Tuple[HalBuffer, int, int]:
        assert self._ws_buf is not None
        off, sz = self._ws[name]
        return (self._ws_buf, off, sz)

    def _p32_bind(self, name: str) -> Tuple[HalBuffer, int, int]:
        assert self._param_f32_buf is not None
        off, sz = self._param_f32[name]
        return (self._param_f32_buf, off, sz)

    def _raw_dense_bind(self, name: str) -> Tuple[HalBuffer, int, int]:
        assert self.dense_buf is not None
        v = self.dense_views[name]
        return (self.dense_buf, v.stream0_off, v.stream0_bytes)

    def _dispatch_dense_linear(
        self,
        weight_name: str,
        x_ws: str,
        y_ws: str,
        add_flag: int = 0,
        barrier_after: bool = True,
    ) -> None:
        """Dispatches a dense 2D BF16 projection (tANS W64, W2_ZSKIP, or RAW fallback)."""
        assert self.hal is not None and self.dense_buf is not None
        v = self.dense_views[weight_name]
        n_out, k_in = v.shape[0], v.shape[1]

        if v.codec == NC16_CODEC_BF16_TANS_W64:
            lut_buf, lut_off = self.lut_views[v.table_id]
            stream_words = v.stream1_bytes // 4
            gx = (n_out + 63) // 64
            self.hal.batch_dispatch(
                self.kernels["nc16_tans_bf16_gemv"],
                (gx, 1, 1),
                [n_out, k_in, stream_words, i32_to_u64(add_flag)],
                [
                    self._ws_bind(x_ws),
                    (lut_buf, lut_off, 4096),
                    (self.dense_buf, v.stream0_off, v.stream0_bytes),
                    (self.dense_buf, v.stream1_off, v.stream1_bytes),
                    (self.dense_buf, v.stream2_off, v.stream2_bytes),
                    self._ws_bind(y_ws),
                ],
                barrier_after=barrier_after,
            )
        elif v.codec == NC16_CODEC_BF16_W2_ZSKIP:
            lut_buf, lut_off = self.lut_views[v.table_id]
            stream_words = v.stream1_bytes // 4
            n_tiles = n_out // 768
            k_split = 32
            self.hal.batch_dispatch(
                self.kernels["nc16_tans_bf16_w2_zskip"],
                (n_tiles, k_split, 1),
                [k_in, stream_words],
                [
                    self._ws_bind(x_ws),
                    (lut_buf, lut_off, 4096),
                    (self.dense_buf, v.stream0_off, v.stream0_bytes),
                    (self.dense_buf, v.stream1_off, v.stream1_bytes),
                    (self.dense_buf, v.stream2_off, v.stream2_bytes),
                    self._ws_bind("zskip_partial"),
                ],
                barrier_after=True,
            )
            wg_c = (n_out + 255) // 256
            self.hal.batch_dispatch(
                self.kernels["nc16_tans_bf16_w2_zskip_combine"],
                (wg_c, 1, 1),
                [n_out, k_split, i32_to_u64(add_flag)],
                [self._ws_bind("zskip_partial"), self._ws_bind(y_ws)],
                barrier_after=barrier_after,
            )
        elif v.codec == NC16_CODEC_RAW:
            # Flush pending batch, compute tiny raw matvec on CPU in coherent RAM, reopen batch
            self.hal.batch_submit_and_wait()
            x_off, _ = self._ws[x_ws]
            y_off, _ = self._ws[y_ws]
            xv = self._ws_buf.f32(x_off, k_in)
            w_u8 = self.dense_buf.u8(v.stream0_off, v.stream0_bytes)
            wf = _bf16_bytes_to_f32(w_u8).reshape(n_out, k_in)
            res = wf @ xv
            yv = self._ws_buf.f32(y_off, n_out)
            if add_flag:
                yv[:] += res
            else:
                yv[:] = res
            self.hal.batch_begin()
        else:
            raise ValueError(f"unsupported codec {v.codec} for {weight_name}")

    def _dispatch_gdp_mixer(self, sub: int, gdp_idx: int, x_ws: str, upd_ws: str) -> None:
        assert self.hal is not None and self._gdp_state_buf is not None
        p = f"layers.{sub}.attention."
        # 6 independent in-proj GEMVs -> 0 intermediate barriers!
        self._dispatch_dense_linear(p + "wo_gate.weight", x_ws, "gdp_gate", barrier_after=False)
        self._dispatch_dense_linear(p + "wv.weight", x_ws, "gdp_v", barrier_after=False)
        self._dispatch_dense_linear(p + "wk.weight", x_ws, "gdp_k", barrier_after=False)
        self._dispatch_dense_linear(p + "wq.weight", x_ws, "gdp_q", barrier_after=False)
        self._dispatch_dense_linear(p + "w_beta.weight", x_ws, "gdp_beta", barrier_after=False)
        self._dispatch_dense_linear(p + "w_decay.weight", x_ws, "gdp_decay", barrier_after=True)

        g_off = self._gdp_offs[gdp_idx]
        self.hal.batch_dispatch(
            self.kernels["nc16_gdp_step"],
            (24, 1, 1),
            [],
            [
                self._ws_bind("gdp_gate"),
                self._ws_bind("gdp_v"),
                self._ws_bind("gdp_k"),
                self._ws_bind("gdp_q"),
                self._ws_bind("gdp_beta"),
                self._ws_bind("gdp_decay"),
                self._raw_dense_bind(p + "v_conv1d.weight"),
                self._raw_dense_bind(p + "k_conv1d.weight"),
                self._raw_dense_bind(p + "q_conv1d.weight"),
                (self._gdp_state_buf, g_off["cv"][0], g_off["cv"][1]),
                (self._gdp_state_buf, g_off["ck"][0], g_off["ck"][1]),
                (self._gdp_state_buf, g_off["cq"][0], g_off["cq"][1]),
                self._p32_bind(p + "decay.A_log"),
                self._p32_bind(p + "decay.dt_bias"),
                self._raw_dense_bind(p + "o_norm.weight"),
                (self._gdp_state_buf, g_off["S"][0], g_off["S"][1]),
                self._ws_bind("gdp_y"),
            ],
            barrier_after=True,
        )
        self._dispatch_dense_linear(p + "wo.weight", "gdp_y", upd_ws, barrier_after=True)

    def _read_raw_dense_f32(self, name: str) -> np.ndarray:
        assert self.dense_buf is not None
        v = self.dense_views[name]
        raw = self.dense_buf.u8(v.stream0_off, v.stream0_bytes)
        if v.dtype == NC16_DTYPE_F32:
            return raw.view(np.float32).copy()
        return _bf16_bytes_to_f32(raw).copy()

    def _write_hot_dsa_kv(self, dsa_idx: int, slot_pos: int, k_new: np.ndarray, v_new: np.ndarray) -> None:
        if self.backend == "loom_gpu" and self._dsa_hot_kv_buf is not None:
            layer_bytes = self.max_hot_kv_tokens * self.cfg.dsa_head_dim * 4
            hk_off = (dsa_idx * 2) * layer_bytes + slot_pos * self.cfg.dsa_head_dim * 4
            hv_off = (dsa_idx * 2 + 1) * layer_bytes + slot_pos * self.cfg.dsa_head_dim * 4
            self._dsa_hot_kv_buf.f32(hk_off, self.cfg.dsa_head_dim)[:] = k_new
            self._dsa_hot_kv_buf.f32(hv_off, self.cfg.dsa_head_dim)[:] = v_new
        else:
            self._dsa_hot_k[dsa_idx, slot_pos] = k_new
            self._dsa_hot_v[dsa_idx, slot_pos] = v_new

    def _read_hot_dsa_kv_slots(self, dsa_idx: int, slots: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.backend == "loom_gpu" and self._dsa_hot_kv_buf is not None:
            layer_bytes = self.max_hot_kv_tokens * self.cfg.dsa_head_dim * 4
            hk_off = (dsa_idx * 2) * layer_bytes
            hv_off = (dsa_idx * 2 + 1) * layer_bytes
            hk = self._dsa_hot_kv_buf.f32(hk_off, self.max_hot_kv_tokens * self.cfg.dsa_head_dim).reshape(
                self.max_hot_kv_tokens, self.cfg.dsa_head_dim
            )
            hv = self._dsa_hot_kv_buf.f32(hv_off, self.max_hot_kv_tokens * self.cfg.dsa_head_dim).reshape(
                self.max_hot_kv_tokens, self.cfg.dsa_head_dim
            )
            return hk[slots], hv[slots]
        return self._dsa_hot_k[dsa_idx, slots], self._dsa_hot_v[dsa_idx, slots]

    def select_and_gather_dsa_kv(
        self,
        dsa_idx: int,
        n_total: int,
        iq: np.ndarray,
        iw: np.ndarray,
        topk: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        """0-FN bit-exact Canopy DSA top-k selection + aligned 4096B batched O_DIRECT cold gather.

        Replaces the legacy sliding-window fallback with real DsaExactPruner top-k
        selection over SsdKvPager's stored per-page (mu_B, r_B) Canopy bounds.
        Returns (selected_indices[n_ctx], k_buf[n_ctx, 256], v_buf[n_ctx, 256], stats).
        """
        req_topk = int(self.cfg.dsa_topk if topk is None else topk)
        if n_total <= req_topk:
            sel_idx = np.arange(n_total, dtype=np.uint32)
            prune_stats = {
                "total_tokens": n_total,
                "total_pages": (n_total + self.kv_pager.tokens_per_page - 1) // self.kv_pager.tokens_per_page,
                "canopy_pruned_pages": 0,
                "exact_scored_tokens": n_total,
            }
        else:
            sel_idx, _scores, prune_stats = self.kv_pager.select_topk(
                dsa_idx, iq, iw, n_total, req_topk
            )

        n_ctx = len(sel_idx)
        k_buf = np.empty((n_ctx, self.cfg.dsa_head_dim), dtype=np.float32)
        v_buf = np.empty((n_ctx, self.cfg.dsa_head_dim), dtype=np.float32)
        if n_ctx == 0:
            return sel_idx, k_buf, v_buf, prune_stats

        # Split selected positions into hot RAM window vs cold SSD pages
        ages = np.int64(n_total) - sel_idx.astype(np.int64)
        hot_mask = ages <= self.max_hot_kv_tokens
        hot_pos = np.nonzero(hot_mask)[0]
        cold_pos = np.nonzero(~hot_mask)[0]

        if hot_pos.size > 0:
            hot_slots = (sel_idx[hot_pos] % self.max_hot_kv_tokens).astype(np.int64)
            hk_sel, hv_sel = self._read_hot_dsa_kv_slots(dsa_idx, hot_slots)
            k_buf[hot_pos] = hk_sel
            v_buf[hot_pos] = hv_sel

        if cold_pos.size > 0:
            # Single deduplicated 4096B-aligned batched O_DIRECT io_uring gather (0 -EINVAL!)
            cold_toks = sel_idx[cold_pos]
            raw_kv = self.kv_pager.gather_tokens(dsa_idx, cold_toks)
            lut = _e4m3_lut()
            k_buf[cold_pos] = lut[raw_kv[:, : self.cfg.dsa_head_dim]]
            v_buf[cold_pos] = lut[raw_kv[:, self.cfg.dsa_head_dim :]]

        prune_stats["hot_selected_tokens"] = int(hot_pos.size)
        prune_stats["cold_selected_tokens"] = int(cold_pos.size)
        return sel_idx, k_buf, v_buf, prune_stats

    def _run_dsa_mixer(self, sub: int, dsa_idx: int, token_pos: int, x_ws: str, upd_ws: str) -> None:
        """Executes single-token DSA sparse attention (0-FN Canopy top-2048) + aligned SSD FP8 KV paging."""
        assert self.hal is not None and self._ws_buf is not None
        p = f"layers.{sub}.attention."
        ip = p + "indexer."
        has_idx_weights = (ip + "wq_b.weight") in self.dense_views and (ip + "wk.weight") in self.dense_views

        # 1. Project q[4096], k[256], v[256] (and indexer wk[128], weights_proj[4]) in parallel on GPU
        self._dispatch_dense_linear(p + "wq.weight", x_ws, "dsa_q", barrier_after=False)
        self._dispatch_dense_linear(p + "wk.weight", x_ws, "dsa_k", barrier_after=False)
        self._dispatch_dense_linear(p + "wv.weight", x_ws, "dsa_v", barrier_after=False)
        if has_idx_weights:
            self._dispatch_dense_linear(ip + "wk.weight", x_ws, "dsa_idx_k", barrier_after=False)
            self._dispatch_dense_linear(ip + "weights_proj.weight", x_ws, "dsa_idx_w", barrier_after=True)
        else:
            # Complete previous q/k/v barrier cleanly
            self.hal.batch_submit_and_wait()
        if has_idx_weights:
            self.hal.batch_submit_and_wait()

        # 2. Compute Nemotron4MultiHeadIndexer query/key/weights (unified 1/sqrt(4) * 1/sqrt(128) = 1/sqrt(512))
        k_off, _ = self._ws["dsa_k"]
        v_off, _ = self._ws["dsa_v"]
        k_new = _bf16_round_f32(self._ws_buf.f32(k_off, 256).copy())
        v_new = _bf16_round_f32(self._ws_buf.f32(v_off, 256).copy())

        if has_idx_weights:
            x_off, _ = self._ws[x_ws]
            x_f32 = self._ws_buf.f32(x_off, self.cfg.dim).copy()
            qn_w = self._read_raw_dense_f32(ip + "q_input_norm.weight")
            qn_b = self._read_raw_dense_f32(ip + "q_input_norm.bias")
            q_in = _layer_norm_f32(x_f32, qn_w, qn_b, eps=1e-6)
            qin_off, _ = self._ws["dsa_idx_qin"]
            self._ws_buf.f32(qin_off, self.cfg.dim)[:] = q_in
            self.hal.batch_begin()
            self._dispatch_dense_linear(ip + "wq_b.weight", "dsa_idx_qin", "dsa_idx_q", barrier_after=True)
            self.hal.batch_submit_and_wait()

            iq_off, _ = self._ws["dsa_idx_q"]
            ik_off, _ = self._ws["dsa_idx_k"]
            iw_off, _ = self._ws["dsa_idx_w"]
            iq_new = self._ws_buf.f32(iq_off, self.cfg.dsa_idx_heads * self.cfg.dsa_idx_dim).copy().reshape(
                self.cfg.dsa_idx_heads, self.cfg.dsa_idx_dim
            )
            # Pre-scale iw by 1/sqrt(4) = 0.5 matching Automodel Nemotron4MultiHeadIndexer
            iw_raw = self._ws_buf.f32(iw_off, self.cfg.dsa_idx_heads).copy()
            iw_new = (iw_raw * np.float32(self.cfg.dsa_idx_heads**-0.5)).astype(np.float32)
            kn_w = self._read_raw_dense_f32(ip + "k_norm.weight")
            kn_b = self._read_raw_dense_f32(ip + "k_norm.bias")
            ik_raw = _layer_norm_f32(self._ws_buf.f32(ik_off, self.cfg.dsa_idx_dim).copy(), kn_w, kn_b, eps=1e-6)
            ik_new = _fp8_e4m3_quant_dequant_vec(ik_raw)
        else:
            q_off, _ = self._ws["dsa_q"]
            q_flat = self._ws_buf.f32(q_off, 4096).copy()
            iq_new = q_flat[: self.cfg.dsa_idx_heads * self.cfg.dsa_idx_dim].reshape(
                self.cfg.dsa_idx_heads, self.cfg.dsa_idx_dim
            )
            iw_new = np.full(self.cfg.dsa_idx_heads, 0.5, dtype=np.float32)
            ik_new = _fp8_e4m3_quant_dequant_vec(k_new[: self.cfg.dsa_idx_dim])

        # 3. Append FP8 KV + indexer key to SsdKvPager (auto-computes exact (mu_B, r_B) on every closed 64-tok page)
        kv_fp8 = _fp8_e4m3_pack_kv(k_new, v_new)
        self.kv_pager.append_token_with_idx(dsa_idx, token_pos, kv_fp8, ik_new)

        slot_pos = token_pos % self.max_hot_kv_tokens
        self._write_hot_dsa_kv(dsa_idx, slot_pos, k_new, v_new)

        # 4. Real 0-FN Canopy top-2048 selection + aligned 4096B batched O_DIRECT cold gather
        n_total = token_pos + 1
        sel_idx, k_buf, v_buf, _prune_stats = self.select_and_gather_dsa_kv(
            dsa_idx, n_total, iq_new, iw_new
        )
        n_ctx = len(sel_idx)
        k_ctx_off, _ = self._ws["dsa_k_ctx"]
        v_ctx_off, _ = self._ws["dsa_v_ctx"]
        self._ws_buf.f32(k_ctx_off, n_ctx * 256)[:] = k_buf.ravel()
        self._ws_buf.f32(v_ctx_off, n_ctx * 256)[:] = v_buf.ravel()

        # 5. Run GPU nc16_dsa_decode + wo projection
        self.hal.batch_begin()
        self.hal.batch_dispatch(
            self.kernels["nc16_dsa_decode"],
            (16, 1, 1),
            [n_ctx],
            [
                self._ws_bind("dsa_q"),
                (self._ws_buf, k_ctx_off, n_ctx * 256 * 4),
                (self._ws_buf, v_ctx_off, n_ctx * 256 * 4),
                self._ws_bind("dsa_o"),
            ],
            barrier_after=True,
        )
        self._dispatch_dense_linear(p + "wo.weight", "dsa_o", upd_ws, barrier_after=True)

    def _dispatch_moe_experts_subset(
        self,
        slots_info: Sequence[Tuple[int, int, int, Nc16ExpertSlabHdr]],
    ) -> None:
        """Batches w1_act + w2_raw_zskip (or v2 w2_zskip) for a subset of top-10 experts.
        slots_info: list of (slot_k in 0..9, slab_slot_idx, item_id, slab_hdr).
        """
        if not slots_info:
            return
        assert self.hal is not None and self.slab_alloc is not None and self._ws_buf is not None

        h_act_base, _ = self._ws["h_act"]
        slot_out_base, _ = self._ws["slot_out"]
        top_w_base, _ = self._ws["top_w"]
        w1_desc_base, _ = self._ws["w1_desc"]
        w2_desc_base, _ = self._ws["w2_desc"]
        pool_buf = self.slab_alloc.pool_buf

        # Phase 1: launch all w1_act concurrently (no intermediate barrier!)
        for idx_i, (slot_k, slab_slot, _iid, sh) in enumerate(slots_info):
            s_base = self.slab_alloc.slot_offset(slab_slot)
            na = int(sh.n_alive)
            lut_buf, lut_off = self.lut_views[int(sh.tbl_w1_nib)]
            self._ws_buf.i32(w1_desc_base + slot_k * 32, 8)[:] = [
                na,
                0,
                0,
                int(sh.w1_base_e8m0),
                0,
                0,
                0,
                1,
            ]
            self.hal.batch_dispatch(
                self.kernels["nc16_tans_mxfp4_w1_act"],
                (32, 1, 1),
                [1, na, int(sh.w1_stream_len) // 4],
                [
                    self._ws_bind("h_lat"),
                    self._p32_bind("__slot_id_zero__"),
                    (self._ws_buf, w1_desc_base + slot_k * 32, 32),
                    (lut_buf, lut_off, 4096),
                    (pool_buf, s_base + int(sh.w1_meta_off), int(sh.w1_meta_len)),
                    (pool_buf, s_base + int(sh.w1_stream_off), int(sh.w1_stream_len)),
                    (self._ws_buf, h_act_base + slot_k * 4096 * 4, 4096 * 4),
                ],
                barrier_after=(idx_i == len(slots_info) - 1),
            )

        # Phase 2: launch all w2 (v3 RAW_KM or v2 legacy ZSKIP) concurrently!
        for idx_i, (slot_k, slab_slot, _iid, sh) in enumerate(slots_info):
            s_base = self.slab_alloc.slot_offset(slab_slot)
            self._ws_buf.i32(w2_desc_base + slot_k * 32, 8)[:] = [4096, 0, 0, 0, 0, 0, 0, 0]
            if int(sh.flags) & NC16_SLAB_FLAG_W2_RAW_KM:
                self.hal.batch_dispatch(
                    self.kernels["nc16_tans_mxfp4_w2_raw_zskip"],
                    (32, 1, 1),
                    [1, 128, 4096, int(sh.w2_stream_len)],
                    [
                        (self._ws_buf, h_act_base + slot_k * 4096 * 4, 4096 * 4),
                        self._p32_bind("__slot_id_zero__"),
                        (self._ws_buf, top_w_base + slot_k * 4, 4),
                        (self._ws_buf, w2_desc_base + slot_k * 32, 32),
                        self._p32_bind("__kvalues_mxfp4__"),
                        (pool_buf, s_base + int(sh.w2_scales_off), int(sh.w2_scales_len)),
                        (pool_buf, s_base + int(sh.w2_col_off_off), int(sh.w2_col_off_len)),
                        (pool_buf, s_base + int(sh.w2_stream_off), int(sh.w2_stream_len)),
                        (self._ws_buf, slot_out_base + slot_k * 32 * 768 * 4, 32 * 768 * 4),
                    ],
                    barrier_after=(idx_i == len(slots_info) - 1),
                )
            elif int(sh.flags) & NC16_SLAB_FLAG_W2_ZSKIP:
                lut_buf, lut_off = self.lut_views[int(sh.tbl_w2_nib)]
                self.hal.batch_dispatch(
                    self.kernels["nc16_tans_mxfp4_w2_zskip"],
                    (32, 1, 1),
                    [1, 128, 4096, int(sh.w2_stream_len) // 4],
                    [
                        (self._ws_buf, h_act_base + slot_k * 4096 * 4, 4096 * 4),
                        self._p32_bind("__slot_id_zero__"),
                        (self._ws_buf, top_w_base + slot_k * 4, 4),
                        (self._ws_buf, w2_desc_base + slot_k * 32, 32),
                        (lut_buf, lut_off, 4096),
                        (pool_buf, s_base + int(sh.w2_scales_off), int(sh.w2_scales_len)),
                        (pool_buf, s_base + int(sh.w2_col_off_off), int(sh.w2_col_off_len)),
                        (pool_buf, s_base + int(sh.w2_stream_off), int(sh.w2_stream_len)),
                        (self._ws_buf, slot_out_base + slot_k * 32 * 768 * 4, 32 * 768 * 4),
                    ],
                    barrier_after=(idx_i == len(slots_info) - 1),
                )
            else:
                raise ValueError(f"unsupported expert slab w2 flags=0x{int(sh.flags):x}")

    def _run_block_loom_gpu(
        self,
        spec: SublayerSpec,
        token_pos: int,
        abliterate: bool = False,
    ) -> None:
        """Executes ONE logical block (1 or 2 sublayers) on gfx1151 via pure C++ Loom HAL."""
        if self.decode_step is not None:
            self.decode_step.run_block(spec.block_idx, token_pos, abliterate=abliterate)
            return
        assert self.hal is not None and self._ws_buf is not None
        sub = spec.sub_idx
        p = f"layers.{sub}."

        if spec.ltype == "mlp":
            self.hal.batch_begin()
            self.hal.batch_dispatch(
                self.kernels["nc16_read_streams_rmsnorm"],
                (1, 1, 1),
                [self.cfg.dim, f32_to_u64(self.cfg.rms_eps)],
                [
                    self._ws_bind("streams"),
                    self._p32_bind(p + "ffn_connection.reader.read_logit"),
                    self._raw_dense_bind(p + "ffn_norm.weight"),
                    self._ws_bind("x_norm"),
                ],
                barrier_after=True,
            )
            self._dispatch_dense_linear(p + "ffn.ffn.w1.weight", "x_norm", "mlp_z", barrier_after=True)
            self.hal.batch_dispatch(
                self.kernels["nc16_clamped_relu2"],
                ((self.cfg.dense_ffn_dim + 255) // 256, 1, 1),
                [self.cfg.dense_ffn_dim, f32_to_u64(self.cfg.clamp_relu2)],
                [self._ws_bind("mlp_z"), self._ws_bind("mlp_a")],
                barrier_after=True,
            )
            self._dispatch_dense_linear(p + "ffn.ffn.w2.weight", "mlp_a", "upd", barrier_after=True)
            self.hal.batch_dispatch(
                self.kernels["nc16_write_streams"],
                ((self.cfg.dim + 255) // 256, 1, 1),
                [self.cfg.dim],
                [
                    self._ws_bind("streams"),
                    self._ws_bind("upd"),
                    self._p32_bind(p + "ffn_connection.writer.write_logit"),
                    self._p32_bind(p + "ffn_connection.writer.discount.retention_logit"),
                ],
                barrier_after=True,
            )
            self._maybe_dispatch_abliterate(spec.block_idx, abliterate)
            self.hal.batch_submit_and_wait()
            return

        if spec.ltype == "linear_attention":
            self.hal.batch_begin()
            self.hal.batch_dispatch(
                self.kernels["nc16_read_streams_rmsnorm"],
                (1, 1, 1),
                [self.cfg.dim, f32_to_u64(self.cfg.rms_eps)],
                [
                    self._ws_bind("streams"),
                    self._p32_bind(p + "attention_connection.reader.read_logit"),
                    self._raw_dense_bind(p + "attention_norm.weight"),
                    self._ws_bind("x_norm"),
                ],
                barrier_after=True,
            )
            self._dispatch_gdp_mixer(sub, spec.gdp_idx, "x_norm", "upd")
            self.hal.batch_dispatch(
                self.kernels["nc16_write_streams"],
                ((self.cfg.dim + 255) // 256, 1, 1),
                [self.cfg.dim],
                [
                    self._ws_bind("streams"),
                    self._ws_bind("upd"),
                    self._p32_bind(p + "attention_connection.writer.write_logit"),
                    self._p32_bind(p + "attention_connection.writer.discount.retention_logit"),
                ],
                barrier_after=True,
            )
            self._maybe_dispatch_abliterate(spec.block_idx, abliterate)
            self.hal.batch_submit_and_wait()
            return

        # Shortcut-MoE block (shortcut_moe_gdp or shortcut_moe_attn)
        assert spec.ltype in ("shortcut_moe_gdp", "shortcut_moe_attn")
        assert self.archive is not None and self.cache is not None and self.rls is not None
        assert self.slab_alloc is not None
        if getattr(self, "_packed_slab_active", False):
            raise RuntimeError(
                "nc16_packed_slab_arena=1 requires the c++ decode-step path; "
                "the python fallback MoE path uses fixed slots and is not packed-aware"
            )

        # Step A: shortcut pre-norm + router logits + latent h[768]
        self.hal.batch_begin()
        self.hal.batch_dispatch(
            self.kernels["nc16_read_streams_rmsnorm"],
            (1, 1, 1),
            [self.cfg.dim, f32_to_u64(self.cfg.rms_eps)],
            [
                self._ws_bind("streams"),
                self._p32_bind(p + "shortcut_moe_reader.read_logit"),
                self._raw_dense_bind(p + "shortcut_moe_pre_norm.weight"),
                self._ws_bind("routed_in"),
            ],
            barrier_after=True,
        )
        self._dispatch_dense_linear(p + "gate.weight", "routed_in", "router_logits", barrier_after=False)
        self._dispatch_dense_linear(p + "routed_expert_down_proj.weight", "routed_in", "h_lat", barrier_after=True)
        self.hal.batch_submit_and_wait()

        # Step B: Exact FP32 router top-10 + RLS prediction + UnifiedExpertCache lookup
        rl_off, _ = self._ws["router_logits"]
        hl_off, _ = self._ws["h_lat"]
        rb_off, _ = self._param_f32[p + "router_biases"]

        r_logits = self._ws_buf.f32(rl_off, self.cfg.n_experts)
        r_bias = self._param_f32_buf.f32(rb_off, self.cfg.n_experts)
        h_lat = _bf16_round_f32(self._ws_buf.f32(hl_off, self.cfg.expert_latent_dim).copy())
        self._ws_buf.f32(hl_off, self.cfg.expert_latent_dim)[:] = h_lat

        scores = 1.0 / (1.0 + np.exp(-np.clip(r_logits, -60.0, 60.0)))
        keys = scores + r_bias
        # Exact top-10 with lower-index tie-break (stable argsort on -keys)
        top10 = np.argsort(-keys, kind="mergesort")[: self.cfg.topk].astype(np.int32)
        top10_scores = scores[top10]
        top10_w = (top10_scores / np.sum(top10_scores) * self.cfg.route_scale).astype(np.float32)

        tw_off, _ = self._ws["top_w"]
        self._ws_buf.f32(tw_off, self.cfg.topk)[:] = top10_w

        # Predict RLS hazard for this MoE layer & access UnifiedExpertCache
        moe_idx = spec.moe_idx
        pred_layer = self.rls.predict_layer(moe_idx, h_lat)
        if not hasattr(self, "_pred_all_buf"):
            self._pred_all_buf = np.zeros(
                self.cfg.n_moe_layers * self.cfg.n_experts, dtype=np.float32
            )
        self._pred_all_buf[moe_idx * self.cfg.n_experts : (moe_idx + 1) * self.cfg.n_experts] = pred_layer
        self.cache.begin_token(token_pos, self._pred_all_buf)

        hit_slots: List[Tuple[int, int, int, Nc16ExpertSlabHdr]] = []
        miss_reqs: List[Tuple[int, int, int, int, int]] = []  # (slot_k, slab_slot, iid, file_off, slab_bytes)
        for slot_k in range(self.cfg.topk):
            eid = int(top10[slot_k])
            iid = self.archive.expert_map[(moe_idx, eid)]
            is_hit, evicted = self.cache.access(iid)
            if evicted:
                self.slab_alloc.evict_items(evicted)
            if is_hit and iid in self.slab_alloc.item_to_slot:
                ss = self.slab_alloc.item_to_slot[iid]
                sh = self.slab_alloc.item_hdrs[iid]
                hit_slots.append((slot_k, ss, iid, sh))
            else:
                ss = self.slab_alloc.acquire_slot(iid)
                ed = self.archive.expert_toc[iid]
                miss_reqs.append((slot_k, ss, iid, int(ed.file_offset), int(ed.slab_bytes)))

        # Async background RLS observation (off critical path!)
        self.rls.observe_layer(moe_idx, h_lat, top10)

        # Zero h_act[10, 4096] so dead-neuron columns are guaranteed exact 0.0
        ha_off, ha_sz = self._ws["h_act"]
        self._ws_buf.u8(ha_off, ha_sz)[:] = 0

        # Step C: TRUE GPU-NVMe OVERLAP!
        # Submit Phase 1 (resident hit experts) ASYNC on GPU while io_uring fetches cold misses!
        hit_sig = 0
        if hit_slots:
            self.hal.batch_begin()
            self._dispatch_moe_experts_subset(hit_slots)
            hit_sig = self.hal.batch_submit_async()

        # Batched O_DIRECT io_uring read for ALL cold misses straight into aligned HAL slab slots!
        miss_slots: List[Tuple[int, int, int, Nc16ExpertSlabHdr]] = []
        if miss_reqs:
            uring_ops = [
                (foff, sbytes, self.slab_alloc.slot_host_ptr(ss))
                for (_sk, ss, _iid, foff, sbytes) in miss_reqs
            ]
            self.archive.uring.read_batch_direct(uring_ops)
            for sk, ss, iid, _foff, _sbytes in miss_reqs:
                sh = self.archive.read_slab_header_from_ptr(
                    self.slab_alloc.pool_buf.u8(self.slab_alloc.slot_offset(ss), 640)
                )
                self.slab_alloc.item_hdrs[iid] = sh
                miss_slots.append((sk, ss, iid, sh))

        if hit_sig:
            self.hal.wait(hit_sig)

        # Step D: Phase 2 (cold miss experts + combine + latent_norm + up_proj + mixer + shared_experts!)
        self.hal.batch_begin()
        if miss_slots:
            self._dispatch_moe_experts_subset(miss_slots)

        # Combine all 10 slots x 32 k-splits -> routed_sum[768]
        self.hal.batch_dispatch(
            self.kernels["nc16_tans_mxfp4_w2_combine"],
            (3, 1, 1),
            [self.cfg.topk * 32],
            [self._ws_bind("slot_out"), self._ws_bind("routed_sum")],
            barrier_after=True,
        )
        # latent_norm + up_proj -> routed_out[3072]
        self.hal.batch_dispatch(
            self.kernels["nc16_rmsnorm_f32"],
            (1, 1, 1),
            [self.cfg.expert_latent_dim, f32_to_u64(self.cfg.rms_eps), i32_to_u64(1)],
            [
                self._ws_bind("routed_sum"),
                self._raw_dense_bind(p + "routed_expert_norm.weight"),
                self._ws_bind("routed_norm"),
            ],
            barrier_after=True,
        )
        self._dispatch_dense_linear(p + "routed_expert_up_proj.weight", "routed_norm", "routed_out", barrier_after=True)

        # Mixer (GDP or DSA)
        self.hal.batch_dispatch(
            self.kernels["nc16_read_streams_rmsnorm"],
            (1, 1, 1),
            [self.cfg.dim, f32_to_u64(self.cfg.rms_eps)],
            [
                self._ws_bind("streams"),
                self._p32_bind(p + "attention_connection.reader.read_logit"),
                self._raw_dense_bind(p + "attention_norm.weight"),
                self._ws_bind("x_norm"),
            ],
            barrier_after=True,
        )
        if spec.ltype == "shortcut_moe_gdp":
            self._dispatch_gdp_mixer(sub, spec.gdp_idx, "x_norm", "upd")
        else:
            self._run_dsa_mixer(sub, spec.dsa_idx, token_pos, "x_norm", "upd")

        self.hal.batch_dispatch(
            self.kernels["nc16_write_streams"],
            ((self.cfg.dim + 255) // 256, 1, 1),
            [self.cfg.dim],
            [
                self._ws_bind("streams"),
                self._ws_bind("upd"),
                self._p32_bind(p + "attention_connection.writer.write_logit"),
                self._p32_bind(p + "attention_connection.writer.discount.retention_logit"),
            ],
            barrier_after=True,
        )

        # Shared experts + routed + shared -> write_streams
        self.hal.batch_dispatch(
            self.kernels["nc16_read_streams_rmsnorm"],
            (1, 1, 1),
            [self.cfg.dim, f32_to_u64(self.cfg.rms_eps)],
            [
                self._ws_bind("streams"),
                self._p32_bind(p + "ffn_connection.reader.read_logit"),
                self._raw_dense_bind(p + "ffn_norm.weight"),
                self._ws_bind("shared_in"),
            ],
            barrier_after=True,
        )
        self._dispatch_dense_linear(p + "shared_experts.w1.weight", "shared_in", "shared_z", barrier_after=True)
        self.hal.batch_dispatch(
            self.kernels["nc16_clamped_relu2"],
            ((self.cfg.shared_hidden_dim + 255) // 256, 1, 1),
            [self.cfg.shared_hidden_dim, f32_to_u64(self.cfg.clamp_relu2)],
            [self._ws_bind("shared_z"), self._ws_bind("shared_a")],
            barrier_after=True,
        )
        self._dispatch_dense_linear(p + "shared_experts.w2.weight", "shared_a", "shared_out", barrier_after=True)
        self.hal.batch_dispatch(
            self.kernels["nc16_vec_add_f32"],
            ((self.cfg.dim + 255) // 256, 1, 1),
            [self.cfg.dim],
            [self._ws_bind("routed_out"), self._ws_bind("shared_out"), self._ws_bind("upd")],
            barrier_after=True,
        )
        self.hal.batch_dispatch(
            self.kernels["nc16_write_streams"],
            ((self.cfg.dim + 255) // 256, 1, 1),
            [self.cfg.dim],
            [
                self._ws_bind("streams"),
                self._ws_bind("upd"),
                self._p32_bind(p + "ffn_connection.writer.write_logit"),
                self._p32_bind(p + "ffn_connection.writer.discount.retention_logit"),
            ],
            barrier_after=True,
        )
        self._maybe_dispatch_abliterate(spec.block_idx, abliterate)
        self.hal.batch_submit_and_wait()

    def _maybe_dispatch_abliterate(self, block_idx: int, enabled: bool) -> None:
        if not enabled or self.abliteration is None or self._ablit_buf is None:
            return
        entry = self._ablit_offs.get(block_idx)
        if entry is None:
            return
        assert self.hal is not None
        if entry["kind"] == 2:
            # NCAB v2 (CG-NPA-RMD): per-block params, decoupled 2-signal gate.
            # python-side toggle is bool -> steer_mode 1 (false-refusal-only).
            e = entry["entry"]
            self.hal.batch_dispatch(
                self.kernels["nc16_abliterate_v2"],
                (1, 1, 1),
                [
                    self.cfg.dim,
                    int(entry["rank"]),
                    i32_to_u64(1),
                    i32_to_u64(1 if e.norm_preserve else 0),
                    f32_to_u64(e.tau_ref),
                    f32_to_u64(e.tau_harm),
                    f32_to_u64(e.alpha),
                    f32_to_u64(e.ramp_width),
                    f32_to_u64(e.read_w[0]),
                    f32_to_u64(e.read_w[1]),
                    f32_to_u64(e.read_w[2]),
                ],
                [
                    self._ws_bind("streams"),
                    (self._ablit_buf, entry["det_off"], entry["det_len"]),
                    (self._ablit_buf, entry["basis_off"], entry["basis_len"]),
                    (self._ablit_buf, entry["anchor_off"], entry["anchor_len"]),
                ],
                barrier_after=True,
            )
            return
        off, nbytes, rank = entry["off"], entry["bytes"], entry["rank"]
        self.hal.batch_dispatch(
            self.kernels["nc16_abliterate"],
            (3, 1, 1),
            [
                self.cfg.dim,
                rank,
                i32_to_u64(1),
                i32_to_u64(1 if self.abliteration.norm_preserve else 0),
                f32_to_u64(self.abliteration.alpha),
                f32_to_u64(self.abliteration.tau),
            ],
            [self._ws_bind("streams"), (self._ablit_buf, off, nbytes)],
            barrier_after=True,
        )

    # -----------------------------------------------------------------------
    # CPU/Mock deterministic 72-sublayer step (zero GPU/NPU touch)
    # -----------------------------------------------------------------------

    def _apply_abliterate_cpu(self, streams: np.ndarray, block_idx: int, enabled: bool) -> np.ndarray:
        if not enabled or self.abliteration is None:
            return streams
        if self.abliteration.is_v2:
            # NCAB v2 (CG-NPA-RMD) CPU reference (mirrors the wave32 kernel and
            # runtime/ncab_v2.h ncab_v2_apply_cpu). bool toggle -> mode 1.
            from .ncab_v2 import NCAB_V2_MODE_FALSE_REFUSAL, apply_ncab_v2_hook

            entry = self.abliteration.blocks_v2.get(block_idx)
            if entry is None:
                return streams
            h = np.asarray(streams, dtype=np.float32)
            if h.ndim == 2:
                h = h[None, :, :]
                out = apply_ncab_v2_hook(h, entry, steer_mode=NCAB_V2_MODE_FALSE_REFUSAL)
                return out[0]
            return apply_ncab_v2_hook(h, entry, steer_mode=NCAB_V2_MODE_FALSE_REFUSAL)
        r_u16 = self.abliteration.layer_dirs_bf16.get(block_idx)
        if r_u16 is None:
            return streams
        r_f32 = (r_u16.astype(np.uint32) << 16).view(np.float32)
        out = streams.copy()
        for s in range(3):
            v = out[s]
            n2_orig = float(np.dot(v, v))
            mod = False
            for k in range(r_f32.shape[1]):
                p = float(np.dot(v, r_f32[s, k]))
                if p > self.abliteration.tau:
                    v = v - self.abliteration.alpha * (p - self.abliteration.tau) * r_f32[s, k]
                    mod = True
            if mod and self.abliteration.norm_preserve:
                n2_new = float(np.dot(v, v))
                if n2_new > 1e-12:
                    v = v * math.sqrt(n2_orig / n2_new)
            out[s] = v
        return out

    def _step_cpu_mock(self, token_id: int, token_pos: int, abliterate: bool = False) -> np.ndarray:
        """Deterministic 72-sublayer CPU/mock step exercising exact schedule, RLS cache,
        GDP state updates, SSD FP8 DSA KV paging, abliteration hook, and RSS guards."""
        if self.archive is not None and int(self.archive.hdr.embed_rows) > token_id >= 0:
            emb = self.archive.read_embedding_row_f32(token_id)
        else:
            rng = np.random.default_rng(seed=(token_id * 2654435761) & 0xFFFFFFFF)
            emb = rng.standard_normal(self.cfg.dim).astype(np.float32) * 0.1
        streams = np.stack([emb, emb, emb], axis=0)

        pred_all = np.zeros(self.cfg.n_moe_layers * self.cfg.n_experts, dtype=np.float32)
        for spec in self.schedule:
            if spec.ltype in ("linear_attention", "shortcut_moe_gdp"):
                # Lightweight deterministic state advance on GDP recurrent & conv state
                g = spec.gdp_idx
                decay = 0.99
                self._cpu_gdp_S[g, :, 0, 0] = self._cpu_gdp_S[g, :, 0, 0] * decay + streams[0, :24] * 0.01
                self._cpu_gdp_conv_q[g, :, :, 0] = self._cpu_gdp_conv_q[g, :, :, 1]
                self._cpu_gdp_conv_q[g, :, :, 1] = self._cpu_gdp_conv_q[g, :, :, 2]
                self._cpu_gdp_conv_q[g, :, :, 2] = streams[0].reshape(24, 128)

            if spec.ltype == "shortcut_moe_attn":
                d = spec.dsa_idx
                k_vec = streams[0, :256]
                v_vec = streams[1, :256]
                ik_vec = _fp8_e4m3_quant_dequant_vec(streams[2, : self.cfg.dsa_idx_dim])
                self.kv_pager.append_token_with_idx(d, token_pos, _fp8_e4m3_pack_kv(k_vec, v_vec), ik_vec)
                sp = token_pos % self.max_hot_kv_tokens
                self._dsa_hot_k[d, sp] = k_vec
                self._dsa_hot_v[d, sp] = v_vec
                self._dsa_idx_k[d, sp] = ik_vec

            if spec.moe_idx >= 0 and self.cache is not None and self.rls is not None:
                m = spec.moe_idx
                h_lat = streams[0, : self.cfg.expert_latent_dim].copy()
                pred_l = self.rls.predict_layer(m, h_lat)
                pred_all[m * self.cfg.n_experts : (m + 1) * self.cfg.n_experts] = pred_l
                self.cache.begin_token(token_pos, pred_all)
                # Deterministic top-10 experts from token_id + layer
                base = (token_id * 17 + m * 31 + token_pos * 3) % self.cfg.n_experts
                top10 = np.array([(base + k * 7) % self.cfg.n_experts for k in range(self.cfg.topk)], dtype=np.int32)
                for e in top10:
                    iid = (
                        self.archive.expert_map[(m, int(e))]
                        if (self.archive is not None and (m, int(e)) in self.archive.expert_map)
                        else m * self.cfg.n_experts + int(e)
                    )
                    self.cache.access(iid)
                self.rls.observe_layer(m, h_lat, top10)

            streams = self._apply_abliterate_cpu(streams, spec.block_idx, abliterate)

        if self.rls is not None:
            self.rls.end_token()
        self._cpu_streams = streams
        return streams

    # -----------------------------------------------------------------------
    # Public single-token forward & generation API (Pure K=1, Zero MTP)
    # -----------------------------------------------------------------------

    def forward_token(
        self,
        token_id: int,
        token_pos: int,
        abliterate: bool = False,
        compute_logits: bool = True,
    ) -> Optional[np.ndarray]:
        """Executes ONE full 72-sublayer forward pass for token_id at token_pos.
        Returns exact FP32 logits[vocab_size] if compute_logits=True, else None.
        """
        if self.backend == "cpu_mock":
            streams = self._step_cpu_mock(token_id, token_pos, abliterate=abliterate)
            if not compute_logits:
                return None
            # Deterministic logits peaked on a coherent mock continuation token
            logits = np.full(self.cfg.vocab_size, -5.0, dtype=np.float32)
            # Cycle readable ASCII/code tokens deterministically
            next_tok = 1000 + ((int(token_id) * 13 + token_pos * 7 + int(abs(streams[0, 0]) * 1000)) % 4096)
            logits[next_tok] = 10.0
            logits[2] = -2.0  # EOS
            return logits

        # Production loom_gpu backend: single C++ call for all 72 sublayers!
        assert self.archive is not None and self.hal is not None and self._ws_buf is not None
        assert self.decode_step is not None
        mode = NC16_DECODE_FULL_LOGITS if compute_logits else NC16_DECODE_NO_LOGITS
        self.decode_step.step_token(
            token_id=int(token_id),
            token_pos=int(token_pos),
            abliterate=abliterate,
            mode=mode,
            cs_margin=-1e-4,
        )
        if not compute_logits:
            return None
        lg_off, _ = self._ws["logits"]
        v_rows = int(self.archive.dense_toc["output.weight"].shape[0])
        return self._ws_buf.f32(lg_off, v_rows).copy()

    def _sample_from_shortlist(
        self,
        surv_ids: np.ndarray,
        surv_logits: np.ndarray,
        params: SamplingParams,
        rng: np.random.Generator,
    ) -> int:
        if len(surv_ids) == 0:
            raise RuntimeError("empty survivor shortlist")
        if params.temperature <= 0.0:
            return int(surv_ids[int(np.argmax(surv_logits))])
        scaled = surv_logits.astype(np.float64) / float(params.temperature)
        scaled -= np.max(scaled)
        probs = np.exp(scaled)
        probs /= np.sum(probs)
        if params.min_p > 0.0:
            thresh = float(params.min_p) * float(np.max(probs))
            probs = np.where(probs >= thresh, probs, 0.0)
        if params.top_k > 0 and params.top_k < len(probs):
            top_idx = np.argpartition(-probs, params.top_k)[: params.top_k]
            mask = np.zeros_like(probs, dtype=bool)
            mask[top_idx] = True
            probs = np.where(mask, probs, 0.0)
        if 0.0 < params.top_p < 1.0:
            order = np.argsort(-probs)
            csum = np.cumsum(probs[order])
            keep = csum <= params.top_p
            keep[0] = True
            probs_new = np.zeros_like(probs)
            probs_new[order[keep]] = probs[order[keep]]
            probs = probs_new
        s = float(np.sum(probs))
        if s <= 0.0 or not math.isfinite(s):
            return int(surv_ids[int(np.argmax(surv_logits))])
        probs /= s
        return int(surv_ids[int(rng.choice(len(probs), p=probs))])

    def step_and_sample(
        self,
        token_id: int,
        token_pos: int,
        params: SamplingParams,
        rng: np.random.Generator,
        abliterate: bool = False,
    ) -> int:
        """Executes ONE full 72-sublayer token step and returns the next token ID.
        Uses exact 2.08 ms Cauchy-Schwarz lm_head (nc16_lm_head_cs.loom) in C++."""
        if self.backend != "loom_gpu" or self.decode_step is None:
            logits = self.forward_token(token_id, token_pos, abliterate=abliterate, compute_logits=True)
            assert logits is not None
            return self.sample_next_token(logits, params, rng)

        if params.temperature <= 0.0:
            tok_id, _used_full, _, _ = self.decode_step.step_token(
                token_id=int(token_id),
                token_pos=int(token_pos),
                abliterate=abliterate,
                mode=NC16_DECODE_GREEDY_CS,
                cs_margin=-1e-4,
            )
            return int(tok_id)

        if params.min_p > 0.0:
            margin = float(params.temperature) * math.log(float(params.min_p)) - 1e-3
            _tok, used_full, s_ids, s_lgs = self.decode_step.step_token(
                token_id=int(token_id),
                token_pos=int(token_pos),
                abliterate=abliterate,
                mode=NC16_DECODE_SHORTLIST_CS,
                cs_margin=margin,
            )
            if not used_full and s_ids is not None and s_lgs is not None and len(s_ids) > 0:
                return self._sample_from_shortlist(s_ids, s_lgs, params, rng)
            lg_off, _ = self._ws["logits"]
            v_rows = int(self.archive.dense_toc["output.weight"].shape[0])
            return self.sample_next_token(self._ws_buf.f32(lg_off, v_rows), params, rng)

        logits = self.forward_token(token_id, token_pos, abliterate=abliterate, compute_logits=True)
        assert logits is not None
        return self.sample_next_token(logits, params, rng)

    def sample_next_token(
        self, logits: np.ndarray, params: SamplingParams, rng: np.random.Generator
    ) -> int:
        """Pure K=1 bit-exact sampler (greedy when temperature <= 0, else top-k / min-p / top-p)."""
        if params.temperature <= 0.0:
            return int(np.argmax(logits))
        scaled = logits.astype(np.float64) / float(params.temperature)
        scaled -= np.max(scaled)
        probs = np.exp(scaled)
        probs /= np.sum(probs)

        if params.min_p > 0.0:
            thresh = float(params.min_p) * float(np.max(probs))
            probs = np.where(probs >= thresh, probs, 0.0)
        if params.top_k > 0 and params.top_k < len(probs):
            top_idx = np.argpartition(-probs, params.top_k)[: params.top_k]
            mask = np.zeros_like(probs, dtype=bool)
            mask[top_idx] = True
            probs = np.where(mask, probs, 0.0)
        if 0.0 < params.top_p < 1.0:
            order = np.argsort(-probs)
            csum = np.cumsum(probs[order])
            keep = csum <= params.top_p
            keep[0] = True
            probs_new = np.zeros_like(probs)
            probs_new[order[keep]] = probs[order[keep]]
            probs = probs_new

        s = float(np.sum(probs))
        if s <= 0.0 or not math.isfinite(s):
            return int(np.argmax(logits))
        probs /= s
        return int(rng.choice(len(probs), p=probs))

    def ingest_npu_handoff(
        self, handoff: UnifiedThpHandoffBuffer, token_ids: Sequence[int]
    ) -> str:
        """Ingests zero-copy UnifiedThpHandoffBuffer state from XdnaNpuPrefillDriver
        straight into decode buffers (final streams, 32L FP32 GDP states, 8L DSA KV)."""
        mode = handoff.handoff_to_decode_engine(self)
        self.token_history = list(token_ids)
        self.seq_len = len(token_ids)
        return mode

    # ------------------------------------------------------------------
    # FD-isolated pure-NPU prefill -> GPU v6 decode bridge (#1011/#1005).
    # ------------------------------------------------------------------
    @staticmethod
    def _detect_npu_available() -> bool:
        """True when an NPU node exists. Pure stat() only: never OPENS
        /dev/accel/accel0 (that would violate the CPU-only redline here)."""
        return os.path.exists("/dev/accel/accel0")

    def import_handoff_state(
        self, state: HandoffState, token_ids: Sequence[int], start_pos: int = 0
    ) -> str:
        """Imports a deserialized FD-isolated HandoffState (8L DSA FP8 KV + 32L
        GDP FP32 recurrent state + final streams + prompt position) into the
        GPU decode buffers so K=1 / tlwu decode starts cleanly at prompt_len.

        Bit-exact: the GDP FP32 blob is restored via restore_gdp_state_fp32_bytes
        (0.0 drift), streams via the workspace / CPU mirror, and all 8 DSA layers'
        FP8 KV pages into both kv_pager and _dsa_hot_kv_buf (hot sliding window)."""
        assert_fd_isolated()  # redline: no kfd+accel coexistence in this process
        n_gdp = int(self.cfg.n_gdp_layers)
        expected_gdp = n_gdp * 247296  # GDP_LAYER_ELEMS
        gdp = np.ascontiguousarray(state.gdp_state_f32, dtype=np.float32).ravel()
        if gdp.size == expected_gdp:
            self.restore_gdp_state_fp32_bytes(gdp)
        # Final 3-stream hidden state -> decode workspace / CPU mirror.
        if self.backend == "loom_gpu" and self._ws_buf is not None:
            st_off, _ = self._ws["streams"]
            self._ws_buf.f32(st_off, 3 * int(self.cfg.dim))[:] = state.streams.ravel()
        else:
            self._cpu_streams[:] = state.streams

        # 8L DSA FP8 KV -> SsdKvPager + hot ring buffer (_dsa_hot_kv_buf / _dsa_hot_k,v)!
        n_kv = int(state.n_kv_tokens)
        if n_kv > 0 and state.dsa_kv_fp8 is not None and state.dsa_kv_fp8.size > 0:
            n_d = min(int(self.cfg.n_dsa_layers), int(state.dsa_kv_fp8.shape[0]))
            kv_u8 = np.ascontiguousarray(state.dsa_kv_fp8, dtype=np.uint8)
            if self.kv_pager is not None:
                for d in range(n_d):
                    for i in range(n_kv):
                        self.kv_pager.append_token(d, int(start_pos) + i, kv_u8[d, i])
            lut = _e4m3_lut()
            max_hot = int(self.max_hot_kv_tokens)
            # Only the most recent max_hot tokens need to sit in the hot ring.
            i_start = max(0, n_kv - max_hot)
            k_f32 = lut[kv_u8[:n_d, i_start:n_kv, : self.cfg.dsa_head_dim]]
            v_f32 = lut[kv_u8[:n_d, i_start:n_kv, self.cfg.dsa_head_dim :]]
            tps = np.arange(int(start_pos) + i_start, int(start_pos) + n_kv, dtype=np.int64)
            slots = tps % max_hot
            if self.backend == "loom_gpu" and self._dsa_hot_kv_buf is not None:
                layer_floats = max_hot * int(self.cfg.dsa_head_dim)
                all_f32 = self._dsa_hot_kv_buf.f32(0, int(self.cfg.n_dsa_layers) * 2 * layer_floats)
                for d in range(n_d):
                    hk = all_f32[(d * 2) * layer_floats : (d * 2 + 1) * layer_floats].reshape(
                        max_hot, int(self.cfg.dsa_head_dim)
                    )
                    hv = all_f32[(d * 2 + 1) * layer_floats : (d * 2 + 2) * layer_floats].reshape(
                        max_hot, int(self.cfg.dsa_head_dim)
                    )
                    hk[slots] = k_f32[d]
                    hv[slots] = v_f32[d]
            elif self._dsa_hot_k.size:
                for d in range(n_d):
                    self._dsa_hot_k[d, slots] = k_f32[d]
                    self._dsa_hot_v[d, slots] = v_f32[d]

        self.token_history = list(token_ids)
        self.seq_len = int(state.prompt_len)
        # All state sections were copied into GPU/CPU decode buffers (or the
        # pager / radix cache); drop the deserialized handoff views immediately
        # so the large KV/GDP arrays (76-92+ MiB) are not retained.
        self.last_prefill_handoff = None
        return "fd_isolated_npu"

    def run_fd_isolated_npu_prefill(
        self,
        prompt_ids: Sequence[int],
        n_kv_tokens: int = 0,
        vocab_size: int = 0,
        with_logits: bool = False,
        child_argv: Optional[Sequence[str]] = None,
        env_extra: Optional[Dict[str, str]] = None,
        timeout_sec: float = 600.0,
        start_pos: int = 0,
        ckpt_pos: int = 0,
        req_bytes: Optional[bytes] = None,
    ):
        """Runs the pure solo NPU prefill in an ISOLATED child process and returns
        the deserialized HandoffState. The parent never opens /dev/accel/accel0;
        the child never opens /dev/kfd; the parent only reads the shared memfd
        after wait() confirms the child (and its NPU fd) has exited.

        Cleanly serializes /dev/accel/accel0 with nc16_tlwu_daemon via
        self._npu_device_lock + _suspend_tlwu_daemon() so prefill and tlwu
        never fight over /dev/accel/accel0!"""
        from .npu_prefill_bridge import compute_handoff_layout

        has_ckpt_gdp = int(ckpt_pos) > int(start_pos) and int(ckpt_pos) < len(prompt_ids)
        layout = compute_handoff_layout(
            n_gdp_layers=int(self.cfg.n_gdp_layers),
            n_dsa_layers=int(self.cfg.n_dsa_layers),
            dim=int(self.cfg.dim),
            n_kv_tokens=int(n_kv_tokens),
            vocab_size=int(vocab_size),
            has_logits=bool(with_logits),
            has_ckpt_gdp=has_ckpt_gdp,
        )
        if child_argv is None:
            child_argv = [sys.executable, "-m", "engine.npu_prefill_bridge"]
        if req_bytes is None and self.archive is not None:
            from .npu_prefill_child import pack_prefill_request

            init_gdp = None
            init_kv = None
            if int(start_pos) > 0:
                init_gdp = np.frombuffer(
                    self.serialize_gdp_state_fp32_bytes(), dtype=np.float32
                ).copy()
                # Pack up to last max_hot_kv_tokens of past DSA KV for warm continuation
                n_past_kv = min(int(start_pos), int(self.max_hot_kv_tokens))
                p0 = int(start_pos) - n_past_kv
                init_kv = np.empty(
                    (int(self.cfg.n_dsa_layers), n_past_kv, int(self.cfg.dsa_kv_bytes_per_tok_per_layer)),
                    dtype=np.uint8,
                )
                slots = np.arange(p0, int(start_pos), dtype=np.int64) % int(self.max_hot_kv_tokens)
                for d in range(int(self.cfg.n_dsa_layers)):
                    hk, hv = self._read_hot_dsa_kv_slots(d, slots)
                    for j in range(n_past_kv):
                        init_kv[d, j] = _fp8_e4m3_pack_kv(hk[j], hv[j])
            req_bytes = pack_prefill_request(
                nc16_path=self.archive.path,
                prompt_ids=prompt_ids,
                start_pos=int(start_pos),
                ckpt_pos=int(ckpt_pos),
                init_gdp_f32=init_gdp,
                init_dsa_kv_fp8=init_kv,
            )

        with self._npu_device_lock:
            self._suspend_tlwu_daemon()
            orchestrator = FdIsolatedNpuPrefill(timeout_sec=timeout_sec)
            result = orchestrator.run_isolated(
                total_bytes=layout.total_bytes,
                child_argv=child_argv,
                env_extra=env_extra,
                req_bytes=req_bytes,
            )
        if result.child_exit_code != 0:
            raise RuntimeError(
                f"FD-isolated NPU prefill child pid {result.child_pid} "
                f"exited rc={result.child_exit_code}"
            )
        return result

    def _suspend_tlwu_daemon(self) -> None:
        """Cleanly stops nc16_tlwu_daemon so /dev/accel/accel0 has 0 holders
        before spawning the FD-isolated NPU prefill child."""
        if self._tlwu_daemon is not None:
            try:
                self._tlwu_daemon.shutdown(timeout_s=5.0)
            except Exception:
                try:
                    self._tlwu_daemon.close()
                except Exception:
                    pass
            self._tlwu_daemon = None

    def _cut_tlwu_draft(
        self, chosen: Sequence[int], step_probs: Sequence[float]
    ) -> Tuple[List[int], Optional[List[float]]]:
        """Calibrated pre-verify draft truncation (p_top1 collapse only)."""
        cut = self._tlwu_causal_cut.cut(list(chosen), list(step_probs))
        kept = [int(t) for t in cut.tokens]
        if not kept:
            return [], None
        cum_p: List[float] = [1.0]
        acc_p = 1.0
        for sp in cut.confs:
            acc_p *= max(0.0, min(1.0, float(sp)))
            cum_p.append(acc_p)
        return kept, cum_p

    def _live_crystalball_hook(self, token_id: int, token_pos: int, mode: int) -> None:
        """Live K=1 Crystal-Ball hook (opt-in via NC16_CB_LIVE=guidance|plan).

        Runs after each decode step. Reads the exact post-RMSNorm final
        readout h_t (ws.x_norm, the #1018 trace-tap training space), updates
        UnifiedExpertCache eviction guidance with the raw P_need[28,512], and
        in "plan" mode stages the next token's predicted cold union, pumping
        only a small high-confidence early-layer subset. Conservative
        semantics matching _plan_and_stage_crystalball_raw: calibrated
        theta_w1 (0.68, not the loose bin default 0.35), full slabs only (the
        C++ pump reads full slab extents), no epoch commit, and no
        mask-without-submit. 100% lossless: only affects eviction/prefetch
        order, never routing or math.
        """
        head = self.crystalball_head
        ds = self.decode_step
        if head is None or not getattr(head, "enabled", False) or ds is None:
            return
        cb_mode = getattr(self, "_cb_live_mode", "")
        if cb_mode not in ("guidance", "plan"):
            return
        t0 = time.perf_counter()
        h = ds.read_final_h_f32()
        if h is None:
            return
        st = self._cb_live_stats
        try:
            if cb_mode == "guidance":
                # p_need only: thresholds above 1.0 admit no candidates.
                _, pn = head.plan_prefetch(
                    h,
                    path_weights=None,
                    resident_bitmap=None,
                    theta_w1=2.0,
                    theta_full=2.0,
                    max_candidates=0,
                    return_p_need=True,
                )
                ds.set_eviction_guidance(pn)
                st["guidance_updates"] += 1
            else:
                bm = None
                if hasattr(ds, "get_resident_bitmap"):
                    bm = ds.get_resident_bitmap(
                        int(self.cfg.n_moe_layers), int(self.cfg.n_experts)
                    )
                theta_w1 = float(
                    os.environ.get("NC16_CB_THETA_W1", "0.68")
                )
                plan, pn = head.plan_prefetch(
                    h,
                    path_weights=None,
                    resident_bitmap=bm,
                    theta_w1=theta_w1,
                    theta_full=float(head.theta_full),
                    max_candidates=24,
                    return_p_need=True,
                )
                ds.set_eviction_guidance(pn)
                st["guidance_updates"] += 1
                st["plan_items"] += len(plan)
                if plan:
                    # Full slabs only: the C++ pump reads full slab extents
                    # (PrefetchEntry carries no slab_mode), so never label a
                    # full-slab read W1_ONLY.
                    items = [
                        (int(it.layer_id), int(it.expert_id), float(it.p_need), 0)
                        for it in plan
                    ]
                    epoch = self._cb_epoch + 1
                    self._cb_epoch = epoch
                    staged = int(
                        ds.stage_crystalball_prefetch(items, epoch=int(epoch))
                    )
                    st["staged"] += staged
                    if staged > 0 and hasattr(ds, "pump_crystalball_prefetch"):
                        # Conservative prologue pump: earliest-layer
                        # high-confidence subset only, small submit cap, so CB
                        # reads never starve next-token demand (QD headroom).
                        pumped = int(
                            ds.pump_crystalball_prefetch(
                                max_layer=int(
                                    os.environ.get("NC16_CB_PUMP_LAYER", "3")
                                ),
                                max_submit=int(
                                    os.environ.get("NC16_CB_PUMP_SUBMIT", "2")
                                ),
                            )
                        )
                        st["pumped"] += pumped
        except Exception:
            st["errors"] += 1
        st["calls"] += 1
        st["head_us"] += int((time.perf_counter() - t0) * 1e6)

    def _plan_and_stage_crystalball_raw(
        self,
        raw_h: bytes,
        n_rows: int,
        path_probs: Optional[Sequence[float]],
        epoch: int,
        *,
        pump_prologue: bool = True,
    ) -> int:
        """Runs CrystalBallHead on TLWU hidden rows with the REAL live
        UnifiedExpertCache resident_bitmap, stages genuinely cold slabs, and
        optionally pumps early-layer (M00..M03) NVMe reads asynchronously."""
        head = self.crystalball_head
        if (
            head is None
            or not getattr(head, "enabled", False)
            or self.decode_step is None
            or n_rows <= 0
            or not hasattr(self.decode_step, "stage_crystalball_prefetch")
        ):
            return 0
        dim = int(self.cfg.dim)
        row_bytes = dim * 2
        if not raw_h or len(raw_h) < (n_rows + 1) * row_bytes:
            return 0
        # Use TLWU draft hidden rows 1..n (final readout representation matching
        # CrystalBall training space; row 0 is the anchor context token).
        rows = np.frombuffer(
            raw_h[row_bytes : (n_rows + 1) * row_bytes], dtype=np.uint16
        ).reshape(n_rows, dim)
        h_f32 = (rows.astype(np.uint32) << 16).view(np.float32)
        if path_probs is not None and len(path_probs) >= n_rows + 1:
            w = np.asarray(path_probs[1 : n_rows + 1], dtype=np.float32)
        else:
            w = np.power(
                np.float32(0.85), np.arange(n_rows, dtype=np.float32)
            )
        bm = None
        if hasattr(self.decode_step, "get_resident_bitmap"):
            bm = self.decode_step.get_resident_bitmap(
                int(self.cfg.n_moe_layers), int(self.cfg.n_experts)
            )
        # Filter directly inside AVX-512 VNNI with REAL live resident_bitmap
        # (~0.18 ms overlapped with GPU Penumbra screen = 0 ms critical path).
        # Pump top-2 high-confidence M00 cold experts during the idle Penumbra
        # screen window; M01..M27 candidates upgrade priority only when GPU
        # router-lookahead agrees (zero NVMe contention!).
        plan_out = head.plan_prefetch(
            h_f32,
            path_weights=w,
            resident_bitmap=bm,
            theta_w1=0.68,
            max_candidates=24,
            return_p_need=True,
        )
        plan, p_need_full = plan_out
        # End-to-end eviction guidance: feed the full cold-union P_need matrix
        # to the live UnifiedExpertCache so eviction protects the next block's
        # predicted cold-tail experts (zero effect on active weights/routing).
        if hasattr(self.decode_step, "set_eviction_guidance"):
            try:
                self.decode_step.set_eviction_guidance(p_need_full)
            except Exception:
                pass
        if not plan:
            return 0
        items = [
            (
                int(it.layer_id),
                int(it.expert_id),
                float(it.p_need),
                int(it.slab_mode),
            )
            for it in plan
        ]
        staged = int(
            self.decode_step.stage_crystalball_prefetch(items, epoch=int(epoch))
        )
        if pump_prologue and staged > 0 and hasattr(
            self.decode_step, "pump_crystalball_prefetch"
        ):
            try:
                self.decode_step.pump_crystalball_prefetch(
                    max_layer=0, max_submit=2
                )
            except Exception:
                pass
        return staged

    def _stage_crystalball_from_tlwu(
        self,
        tlwu_daemon,
        draft_tokens: Sequence[int],
        path_probs: Optional[Sequence[float]],
        epoch: int,
    ) -> int:
        """Runs CrystalBallHead on TLWU draft hidden rows and stages the
        resulting cold-union slabs in the C++ decode-step priority queue."""
        if not draft_tokens:
            return 0
        n = min(len(draft_tokens), int(self.tlwu_max_draft_k), 15)
        if n <= 0:
            return 0
        raw_h = tlwu_daemon.last_hidden_bf16()
        return self._plan_and_stage_crystalball_raw(
            raw_h, n, path_probs, epoch, pump_prologue=True
        )

    def generate_stream(
        self,
        prompt_ids: Sequence[int],
        params: Optional[SamplingParams] = None,
        use_prefix_cache: bool = True,
        use_suffix_spec: Optional[bool] = None,
    ) -> Iterator[Tuple[int, GenerationStats]]:
        """Runs prefill (with ExactRadix FP32 GDP + DSA KV restore when warm-prefill
        is enabled) followed by either pure K=1 decode (default) OR opt-in 100% bit-exact
        --suffix-spec (SuffixDecoding #878 + K=4/8/16 GPU verify #884)."""
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")
        params = params or SamplingParams()
        rng = np.random.default_rng(params.seed)
        spec_engine = self.omni_suffix if self.omni_suffix is not None else self.suffix_spec
        spec_on = (
            bool(self.enable_suffix_spec if use_suffix_spec is None else use_suffix_spec)
            and (spec_engine is not None or self.draft_minmax is not None)
            and not self._v6_spec_fallback  # v6: no multi-token verify-k kernels
        )
        stats = GenerationStats(prompt_tokens=len(prompt_ids), suffix_spec_active=spec_on)

        # 1. Try restoring longest prefix checkpoint (FP32 GDP + DSA KV via WarmPrefillEngine!)
        self.reset_state()
        self._last_npu_prompt_taps_bf16 = None
        # Reset the C++ prefill router histogram so this request's warm
        # seeding only reflects this prompt (NC16_WARM_SEED).
        if self.warm_seed and self.decode_step is not None and self.backend == "loom_gpu":
            self.decode_step.read_router_hist(
                int(self.cfg.n_moe_layers) * int(self.cfg.n_experts), reset=True
            )
        start_pos = 0
        if use_prefix_cache and len(prompt_ids) >= 128:
            matched = self.try_restore_prefix_checkpoint(prompt_ids[:-1])
            if matched > 0:
                start_pos = matched
                stats.cached_tokens = matched
                stats.warm_prefill_restored_tokens = matched

        # 2. Prefill on prompt_ids[start_pos:-1]
        # NCAB v2 defect #4 fix: NEVER steer during prefill of prompt_ids[:-1].
        # Steering is strictly post-prefill (prompt_ids[-1] + decode tokens) so
        # NPU prefill, mock prefill, PrefixCheckpointStore and RadixPrefixCache
        # stay 100% shared and bit-exact between abliterate=False/True requests
        # (prefix checkpoints are keyed on token_ids only, no steer flag).
        prefill_ids = list(prompt_ids[:-1])
        saved_exact_ckpt = False
        if len(prefill_ids) > start_pos:
            delta_tokens = len(prefill_ids) - start_pos
            ckpt_target = (
                (len(prefill_ids) // 128) * 128
                if (use_prefix_cache and len(prefill_ids) >= 128)
                else 0
            )
            if ckpt_target >= 256 and len(prefill_ids) > 1 and prefill_ids[0] == 1:
                # Align checkpoint before the current [INST] (id=3) turn when a
                # short user message just crossed a 128-token boundary, so new
                # sessions / sibling `vibe -p` turns sharing the exact system +
                # tools prefix hit ExactRadixStateCache instead of missing!
                for _i in range(len(prefill_ids) - 1, 127, -1):
                    if prefill_ids[_i] == 3:
                        _pre_inst_ckpt = (_i // 128) * 128
                        if (
                            _pre_inst_ckpt > start_pos
                            and 0 < (ckpt_target - _pre_inst_ckpt) <= 256
                        ):
                            ckpt_target = _pre_inst_ckpt
                        break
            npu_pack_fn = os.environ.get("NC16_NPU_CHILD_PACK_FN", "").strip()
            use_fd_npu = (
                self.prefill_backend == "npu"
                and self._npu_available
                and bool(npu_pack_fn)
                and delta_tokens >= self.npu_prefill_min_tokens
            )
            if use_fd_npu:
                # FD-isolated pure-NPU prefill -> GPU v7 decode bridge (#1085).
                # Parent holds /dev/kfd only; child holds /dev/accel/accel0 only.
                # nc16_tlwu_daemon is cleanly stopped while the child runs so
                # prefill and tlwu never contend on /dev/accel/accel0.
                fd_result = self.run_fd_isolated_npu_prefill(
                    prefill_ids,
                    n_kv_tokens=delta_tokens,
                    vocab_size=int(self.cfg.vocab_size),
                    with_logits=False,
                    start_pos=start_pos,
                    ckpt_pos=ckpt_target,
                )
                self.import_handoff_state(fd_result.state, prefill_ids, start_pos=start_pos)
                _taps_view = getattr(fd_result.state, "tlwu_taps_bf16", None)
                self._last_npu_prompt_taps_bf16 = (
                    None if _taps_view is None else np.ascontiguousarray(_taps_view).copy()
                )
                pf = PrefillResult(
                    final_streams=fd_result.state.streams.copy(),
                    prompt_tokens=len(prefill_ids),
                    cached_tokens=start_pos,
                    computed_tokens=delta_tokens,
                    elapsed_sec=fd_result.wall_sec,
                    driver_mode="fd_isolated_npu",
                    gpu_dispatches=0,
                    npu_dispatches=int(fd_result.state.npu_dispatches),
                    handoff_mode="fd_isolated_memfd",
                )
                if use_prefix_cache and ckpt_target >= 128 and ckpt_target > start_pos:
                    gdp_ovr = None
                    if ckpt_target == len(prefill_ids):
                        gdp_ovr = fd_result.state.gdp_state_f32.tobytes()
                    elif (
                        fd_result.state.ckpt_gdp_f32 is not None
                        and fd_result.state.ckpt_pos == ckpt_target
                    ):
                        gdp_ovr = fd_result.state.ckpt_gdp_f32.tobytes()
                    if gdp_ovr is not None:
                        kv_ovr = (
                            fd_result.state.dsa_kv_fp8[:, :ckpt_target, :]
                            if start_pos == 0 and fd_result.state.n_kv_tokens >= ckpt_target
                            else None
                        )
                        try:
                            if self.radix_cache is not None:
                                self.save_warm_prefix_checkpoint(
                                    prefill_ids[:ckpt_target],
                                    gdp_fp32_override=gdp_ovr,
                                    dsa_kv_fp8_override=kv_ovr,
                                )
                            elif ckpt_target == len(prefill_ids):
                                self.save_prefix_checkpoint(prefill_ids)
                            saved_exact_ckpt = True
                        except OSError:
                            pass
                # Release the zero-copy handoff views + mmap after all consumers.
                fd_result.state = None
            elif isinstance(self.npu_driver, XdnaNpuPrefillDriver) and os.environ.get("NC16_NPU_DIRECT_SMOKE", "0") == "1":
                # Real /dev/accel/accel0 NPU prefill: NEVER calls self.forward_token() on GPU!
                pf: PrefillResult = self.npu_driver.prefill(prefill_ids, start_pos, step_fn=None)
                if pf.handoff is not None:
                    self.ingest_npu_handoff(pf.handoff, prefill_ids)
                else:
                    if self.backend == "loom_gpu" and self._ws_buf is not None:
                        st_off, _ = self._ws["streams"]
                        self._ws_buf.f32(st_off, 3 * self.cfg.dim)[:] = pf.final_streams.ravel()
                    else:
                        self._cpu_streams[:] = pf.final_streams
                assert pf.gpu_dispatches == 0, "XdnaNpuPrefillDriver must have 0 GPU dispatches"
            else:
                gpu_steps = 0
                ckpt_boundary = ckpt_target
                gpu_ckpt_gdp: Optional[bytes] = None
                use_gpu_vk_prefill = (
                    self.backend == "loom_gpu"
                    and self.decode_step is not None
                    and self._vk_ws_buf is not None
                    and self.vk_max_k >= 2
                    and os.environ.get("NC16_GPU_VK_PREFILL", "1") != "0"
                )
                if use_gpu_vk_prefill:
                    # Gear 1: Bit-exact GPU chunked verify_k (K=16, 8, 4, 2, 1) + verify_commit(k)
                    # with abliterate=False and mode=NC16_DECODE_NO_LOGITS (0.0 ULP vs K=1).
                    t_pf0 = time.monotonic()
                    pos = start_pos
                    end = len(prefill_ids)
                    prompt_tap_rows: List[np.ndarray] = []

                    def _collect_prefill_taps(k_rows: int, single: bool) -> None:
                        if (
                            self.draft_mode != "tlwu"
                            or not self.tap_capture
                            or self.decode_step is None
                        ):
                            return
                        try:
                            if single:
                                x_taps, _r, _m = self.decode_step.read_taps()
                                if int(_m[2]) != 0x1F:
                                    return
                                u32 = np.ascontiguousarray(x_taps, dtype=np.float32).view(np.uint32)
                                row = (u32 >> 16).astype(np.uint16).reshape(5, int(self.cfg.dim))
                                prompt_tap_rows.append(row.copy())
                            elif k_rows > 0 and hasattr(self.decode_step, "read_vk_taps"):
                                xt = self.decode_step.read_vk_taps(int(k_rows))
                                u32 = np.ascontiguousarray(xt, dtype=np.float32).view(np.uint32)
                                bf = (u32 >> 16).astype(np.uint16).reshape(
                                    int(k_rows), 5, int(self.cfg.dim)
                                )
                                for ti in range(int(bf.shape[0])):
                                    prompt_tap_rows.append(bf[ti].copy())
                            while len(prompt_tap_rows) > 64:
                                del prompt_tap_rows[0]
                        except Exception:
                            return

                    while pos < end:
                        target_end = ckpt_boundary if (ckpt_boundary > pos) else end
                        rem = target_end - pos
                        k_chunk = 1
                        for cand in (16, 8, 4, 2):
                            if cand <= rem and cand <= self.vk_max_k:
                                k_chunk = cand
                                break
                        if k_chunk == 1:
                            self.decode_step.step_token(
                                token_id=int(prefill_ids[pos]),
                                token_pos=pos,
                                abliterate=False,
                                mode=NC16_DECODE_NO_LOGITS,
                                cs_margin=-1e-4,
                            )
                            _collect_prefill_taps(1, True)
                            pos += 1
                            gpu_steps += 1
                        else:
                            chunk_toks = [int(t) for t in prefill_ids[pos : pos + k_chunk]]
                            k_exec, _, _, _ = self.decode_step.verify_k(
                                chunk_toks,
                                pos,
                                abliterate=False,
                                mode=NC16_DECODE_NO_LOGITS,
                                cs_margin=-1e-4,
                                match_len=0,
                            )
                            _collect_prefill_taps(int(k_exec), False)
                            self.decode_step.verify_commit(int(k_exec), pos)
                            pos += int(k_exec)
                            gpu_steps += 1
                        if (
                            ckpt_boundary >= 128
                            and pos == ckpt_boundary
                            and ckpt_boundary > start_pos
                            and not saved_exact_ckpt
                        ):
                            gpu_ckpt_gdp = self.serialize_gdp_state_fp32_bytes()
                            if self.radix_cache is not None:
                                self.save_warm_prefix_checkpoint(
                                    prefill_ids[:ckpt_boundary],
                                    gdp_fp32_override=gpu_ckpt_gdp,
                                )
                                saved_exact_ckpt = True
                    if prompt_tap_rows:
                        self._last_npu_prompt_taps_bf16 = np.stack(
                            prompt_tap_rows[-64:], axis=0
                        )
                    pf = PrefillResult(
                        final_streams=np.zeros((3, self.cfg.dim), dtype=np.float32),
                        prompt_tokens=len(prefill_ids),
                        cached_tokens=start_pos,
                        computed_tokens=len(prefill_ids) - start_pos,
                        elapsed_sec=time.monotonic() - t_pf0,
                        driver_mode="gpu_vk16",
                        gpu_dispatches=gpu_steps,
                        npu_dispatches=0,
                    )
                else:
                    def _prefill_step(tid: int, pos: int) -> np.ndarray:
                        nonlocal gpu_steps, gpu_ckpt_gdp
                        if self.backend == "cpu_mock":
                            # Strictly post-prefill steering: prompt body never steered.
                            res_s = self._step_cpu_mock(tid, pos, abliterate=False)
                        else:
                            # Explicit mock-only fallback on loom_gpu: honestly count GPU dispatches!
                            gpu_steps += 1
                            self.forward_token(tid, pos, abliterate=False, compute_logits=False)
                            st_off, _ = self._ws["streams"]
                            res_s = self._ws_buf.f32(st_off, 3 * self.cfg.dim).reshape(3, self.cfg.dim).copy()
                        if ckpt_boundary >= 128 and (pos + 1) == ckpt_boundary and ckpt_boundary > start_pos:
                            gpu_ckpt_gdp = self.serialize_gdp_state_fp32_bytes()
                        return res_s

                    if self.backend == "cpu_mock":
                        _prefill_step._nc16_cpu_only = True  # type: ignore[attr-defined]
                    pf = self.npu_driver.prefill(prefill_ids, start_pos, _prefill_step)
                    if gpu_steps > 0:
                        pf.gpu_dispatches = gpu_steps
                    if gpu_ckpt_gdp is not None and self.radix_cache is not None:
                        self.save_warm_prefix_checkpoint(
                            prefill_ids[:ckpt_boundary], gdp_fp32_override=gpu_ckpt_gdp
                        )
                        saved_exact_ckpt = True

            stats.prefill_sec = pf.elapsed_sec
            stats.prefill_mode = pf.driver_mode
            stats.prefill_gpu_dispatches = pf.gpu_dispatches
            self.token_history = list(prefill_ids)
            self.seq_len = len(prefill_ids)

            # Persist exact FP32 GDP + DSA KV prefix checkpoint at 128-token boundary
            if use_prefix_cache and self.seq_len >= 128 and not saved_exact_ckpt:
                if self.seq_len % 128 == 0:
                    self.save_prefix_checkpoint(self.token_history)
                elif self.radix_cache is not None and self.seq_len % 128 == 0:
                    self.save_warm_prefix_checkpoint(self.token_history)
        else:
            stats.prefill_mode = self.npu_driver.mode
            stats.prefill_gpu_dispatches = 0

        # Prefill-histogram warm seeding (NC16_WARM_SEED=1, default off): pin the
        # prompt's hottest experts so the first decode tokens start warm.
        self._warm_seed_from_prefill_hist()

        # Seed active speculative drafter with full prompt (reset session history, keep corpus)
        if spec_on and self.draft_minmax is not None:
            self.draft_minmax.reset(clear_corpus=False, clear_persistent_recap=False)
            self.draft_minmax.append_session(list(prompt_ids), is_prompt=True)
        elif spec_on and spec_engine is not None:
            spec_engine.reset(clear_corpus=False)
            spec_engine.append_session(list(prompt_ids), is_prompt=True)

        # 3. Autoregressive decode (pure K=1 default OR bit-exact opt-in --suffix-spec)
        # Steering is armed HERE and below only: prompt_ids[-1] (emits assistant
        # token 0) plus all decode tokens. prompt_ids[:-1] was never steered.
        ablit = bool(params.abliterate and self.abliteration is not None)
        cur_tok = int(prompt_ids[-1])
        cur_pos = len(prompt_ids) - 1
        max_new = int(params.max_tokens)
        emitted_total = 0
        t_dec0 = time.monotonic()
        exact_rng: Optional[ExactRng] = None
        if spec_on and params.temperature > 0.0:
            exact_rng = ExactRng(
                seed=int(params.seed) if params.seed is not None else 0x5EED123456789ABC
            )

        # Reset per-request TLWU NPU daemon context + DynK when draft_mode=="tlwu"
        # NCAB v2 steering blocks [15,16,17,18,23,26] alter TLWU tap slots
        # 2/3/4 after block 23; prompt prefill is deliberately unsteered, so a
        # steered request would mix steered decode taps with unsteered prompt
        # taps.  Skip TLWU drafting for such requests (target math is still
        # exact; OmniSuffix remains active).
        if (
            ablit
            and self.draft_mode == "tlwu"
            and self.backend == "loom_gpu"
            and not self._ablit_tap_warned
        ):
            self._ablit_tap_warned = True
            print(
                "[tlwu] warning: abliterate=True skips TLWU drafting "
                f"(NCAB v2 tap mismatch blocks {NCAB_V2_TAP_MISMATCH_BLOCKS}: "
                "prompt prefill is unsteered while decode taps are steered)",
                file=sys.stderr,
            )
        tlwu_daemon = (
            self._ensure_tlwu_daemon()
            if (
                spec_on
                and self.draft_mode == "tlwu"
                and self.backend == "loom_gpu"
                and not ablit
            )
            else None
        )
        self._tlwu_step_id = 0
        if self._tlwu_dynk is not None:
            try:
                self._tlwu_dynk.reset()
            except Exception:
                pass

        def _read_taps_bf16() -> Optional[List[bytes]]:
            if self.decode_step is None or not self.tap_capture:
                return None
            try:
                x_taps, _r, _m = self.decode_step.read_taps()
                if int(_m[2]) != 0x1F:
                    return None
                u32 = np.ascontiguousarray(x_taps, dtype=np.float32).view(np.uint32)
                bf16 = (u32 >> 16).astype(np.uint16)
                return [bf16[i].tobytes() for i in range(min(5, bf16.shape[0]))]
            except Exception:
                return None

        def _tlwu_ingest_one(taps_bf16: List[bytes]) -> None:
            if tlwu_daemon is None or not taps_bf16:
                return
            try:
                tlwu_daemon.propose(
                    taps_bf16,
                    [],
                    0,
                    tap_dtype="bf16",
                    step_id=self._tlwu_step_id,
                    timeout_s=2.0,
                )
                self._tlwu_step_id += 1
            except Exception:
                pass

        # Seed TLWU KV cache with prompt tail taps (from NPU prefill or GPU prefill)
        if tlwu_daemon is not None:
            npu_taps = self._last_npu_prompt_taps_bf16
            self._last_npu_prompt_taps_bf16 = None
            if npu_taps is not None and npu_taps.ndim == 3 and npu_taps.shape[0] > 0:
                for ti in range(int(npu_taps.shape[0])):
                    _tlwu_ingest_one([npu_taps[ti, s].tobytes() for s in range(5)])
            else:
                init_tp = _read_taps_bf16()
                if init_tp is not None:
                    _tlwu_ingest_one(init_tp)

        def _project_tlwu_hidden(k_draft: int, anchor_id: int) -> Tuple[Optional[List[int]], Optional[List[float]]]:
            """Projects rows 1..k_draft of tlwu's [16, 3072] BF16 hidden states
            through fast Penumbra Phase A Q4 screen (~2.5 ms) + mmap'd
            CandidateSelector (< 2 ms) into exact draft token IDs + path probs."""
            if tlwu_daemon is None or self.decode_step is None or k_draft <= 0:
                return None, None
            raw_h = tlwu_daemon.last_hidden_bf16()
            row_bytes = int(self.cfg.dim) * 2  # 6,144 B per BF16 row
            end_off = (k_draft + 1) * row_bytes
            if not raw_h or len(raw_h) < end_off:
                return None, None
            # Row 0 is the anchor output; rows 1..k_draft are the k_draft drafts!
            rows_1_to_k = raw_h[row_bytes:end_off]
            if hasattr(self.decode_step, "project_lm_head_screen_topk_bf16"):
                cids, clgs = self.decode_step.project_lm_head_screen_topk_bf16(
                    rows_1_to_k, k_draft, top_k=32
                )
                if self._tlwu_selector is not None:
                    chosen, step_probs = self._tlwu_selector.select_greedy(
                        rows_1_to_k, cids, clgs, anchor_id
                    )
                    return self._cut_tlwu_draft(
                        chosen[:k_draft], step_probs[:k_draft]
                    )
                return [int(cids[i, 0]) for i in range(k_draft)], None
            ids_arr, _ = self.decode_step.project_lm_head_bf16(
                rows_1_to_k, k_draft, cs_margin=-1e-4
            )
            return [int(t) for t in ids_arr[:k_draft]], None

        try:
            while emitted_total < max_new:
                did_spec = False
                tlwu_used = False
                tlwu_draft_req = 0
                horizon_tokens: List[int] = []
                cb_epoch_here = 0
                if spec_on and (spec_engine is not None or self.draft_minmax is not None or tlwu_daemon is not None) and (max_new - emitted_total) >= 2:
                    dm_prop = None
                    prop = None
                    prop_source = "suffix"
                    if self.draft_minmax is not None:
                        dm_prop = self.draft_minmax.propose()
                        prop_dlen = dm_prop.draft_len
                        prop_tokens = dm_prop.tokens[1:]
                        prop_match_len = dm_prop.omni_match_len
                        prop_path_probs = dm_prop.path_probs
                        if getattr(dm_prop, "horizon_tokens", None):
                            horizon_tokens = [int(t) for t in dm_prop.horizon_tokens]
                    else:
                        prop_dlen = 0
                        prop_tokens = []
                        prop_match_len = 0
                        prop_path_probs = None
                        if spec_engine is not None:
                            prop = spec_engine.propose()
                            prop_dlen = prop.draft_len
                            prop_tokens = list(prop.tokens)
                            prop_match_len = prop.match_len
                            prop_source = "omnisuffix"
                            if prop.path_probs:
                                prop_path_probs = [1.0] + [float(p) for p in prop.path_probs]
                            if prop.horizon_tokens:
                                horizon_tokens = [int(t) for t in prop.horizon_tokens]
                        # Hybrid OmniSuffix -> FD-isolated XDNA2 nc16_tlwu_daemon + Penumbra Q4 screen + CandidateSelector + CausalCut!
                        if prop_dlen == 0 and tlwu_daemon is not None:
                            # Adaptive K in {1,2,4,8,15} chosen by DynKController
                            # (no hardcoded K<=6 cap); calibrated CausalCut then
                            # trims only on p_top1 collapse before verify_k.
                            if self._tlwu_dynk is not None:
                                try:
                                    dyn_k = int(self._tlwu_dynk.choose_k())
                                except Exception:
                                    dyn_k = 4
                            else:
                                dyn_k = 4
                            vk_cap = max(1, self.vk_max_k - 1) if self.vk_max_k > 1 else 1
                            dyn_k = max(1, min(dyn_k, self.tlwu_max_draft_k, vk_cap))
                            tlwu_draft_req = int(dyn_k)
                            d_res = None
                            try:
                                d_res = tlwu_daemon.propose(
                                    [],
                                    [cur_tok],
                                    dyn_k,
                                    tap_dtype="bf16",
                                    step_id=self._tlwu_step_id,
                                    timeout_s=2.0,
                                )
                                self._tlwu_step_id += 1
                            except Exception:
                                d_res = None
                            if d_res is not None and getattr(d_res, "status", 1) == 0:
                                # Async CrystalBall overlap: launch VNNI cold-union
                                # planning + M00..M03 NVMe prologue prefetch on a
                                # background thread BEFORE GPU Penumbra screen +
                                # CandidateSelector (~3-5 ms) so planning & initial
                                # NVMe reads are 100% hidden behind drafting!
                                cb_fut = None
                                if (
                                    self.decode_step is not None
                                    and self.crystalball_head is not None
                                    and getattr(self.crystalball_head, "enabled", False)
                                    and hasattr(self.decode_step, "stage_crystalball_prefetch")
                                ):
                                    raw_h_async = tlwu_daemon.last_hidden_bf16()
                                    if raw_h_async:
                                        cb_epoch_here = self._cb_epoch + 1
                                        self._cb_epoch = cb_epoch_here
                                        if self._cb_pool is None:
                                            from concurrent.futures import ThreadPoolExecutor
                                            self._cb_pool = ThreadPoolExecutor(
                                                max_workers=1,
                                                thread_name_prefix="cb-prefetch",
                                            )
                                        cb_fut = self._cb_pool.submit(
                                            self._plan_and_stage_crystalball_raw,
                                            raw_h_async,
                                            int(dyn_k),
                                            None,
                                            cb_epoch_here,
                                            pump_prologue=True,
                                        )
                                proj_toks, proj_probs = _project_tlwu_hidden(dyn_k, cur_tok)
                                if cb_fut is not None:
                                    try:
                                        cb_fut.result()
                                    except Exception:
                                        cb_epoch_here = 0
                                if proj_toks is not None:
                                    prop_tokens = proj_toks
                                    prop_dlen = len(prop_tokens)
                                    prop_match_len = 0
                                    prop_path_probs = proj_probs
                                    prop_source = "tlwu_xdna2"
                                    tlwu_used = True
                                elif d_res.tokens:
                                    prop_tokens = [int(t) for t in d_res.tokens[:dyn_k]]
                                    prop_dlen = len(prop_tokens)
                                    prop_match_len = 0
                                    prop_source = "tlwu_xdna2"
                                    tlwu_used = True
                    max_d = min(
                        prop_dlen,
                        max_new - emitted_total - 1,
                        max(0, self.vk_max_k - 1) if self.backend == "loom_gpu" else prop_dlen,
                    )
                    if max_d >= 1 and not (self.backend == "loom_gpu" and params.temperature > 0.0):
                        did_spec = True
                        draft_toks = [int(t) for t in prop_tokens[:max_d]]
                        batch_toks = [cur_tok] + draft_toks
                        post_job_id = (
                            self.draft_minmax.launch_post_verify(dm_prop)
                            if (self.draft_minmax is not None and dm_prop is not None)
                            else 0
                        )
                        if self.decode_step is not None and hasattr(
                            self.decode_step, "set_horizon_tokens"
                        ):
                            try:
                                self.decode_step.set_horizon_tokens(horizon_tokens)
                            except Exception:
                                pass
                        # #1018 Crystal-Ball live hot-loop: if not already
                        # launched asynchronously during TLWU projection above,
                        # stage synchronously as a fallback.
                        if (
                            cb_epoch_here == 0
                            and self.decode_step is not None
                            and self.crystalball_head is not None
                            and getattr(self.crystalball_head, "enabled", False)
                            and prop_source == "tlwu_xdna2"
                            and tlwu_daemon is not None
                        ):
                            cb_epoch_here = self._cb_epoch + 1
                            self._cb_epoch = cb_epoch_here
                            try:
                                self._stage_crystalball_from_tlwu(
                                    tlwu_daemon, draft_toks, prop_path_probs, cb_epoch_here
                                )
                            except Exception:
                                cb_epoch_here = 0

                        if self.backend == "loom_gpu" and self.decode_step is not None and self._vk_ws_buf is not None:
                            try:
                                k_exec, argmax_ids, _lgs, _uf = self.decode_step.verify_k(
                                    batch_toks,
                                    cur_pos,
                                    abliterate=ablit,
                                    mode=NC16_DECODE_GREEDY_CS,
                                    cs_margin=-1e-4,
                                    match_len=prop_match_len,
                                    path_probs=prop_path_probs[: len(batch_toks)] if prop_path_probs is not None else None,
                                )
                                emitted: List[int] = []
                                acc = 0
                                for i in range(k_exec - 1):
                                    pred_t = int(argmax_ids[i])
                                    if pred_t == int(batch_toks[i + 1]):
                                        emitted.append(pred_t)
                                        acc += 1
                                    else:
                                        emitted.append(pred_t)
                                        break
                                else:
                                    emitted.append(int(argmax_ids[k_exec - 1]))
                                self.decode_step.verify_commit(acc + 1, cur_pos)
                                if tlwu_daemon is not None and self.tap_capture:
                                    try:
                                        if hasattr(self.decode_step, "read_vk_taps"):
                                            vk_taps = self.decode_step.read_vk_taps(acc + 1)
                                            bf16_all = (
                                                np.ascontiguousarray(vk_taps, dtype=np.float32).view(np.uint32) >> 16
                                            ).astype(np.uint16)
                                            for _jt in range(acc + 1):
                                                _tlwu_ingest_one([bf16_all[_jt, _s].tobytes() for _s in range(5)])
                                        else:
                                            _tp1 = _read_taps_bf16()
                                            if _tp1 is not None:
                                                _tlwu_ingest_one(_tp1)
                                    except Exception:
                                        pass
                            except Exception:
                                # H1C: abort any open verify window so rejected speculative
                                # tails never pollute the expert cache.
                                self.decode_step.verify_abort()
                                if cb_epoch_here and hasattr(
                                    self.decode_step, "cancel_crystalball_epoch"
                                ):
                                    try:
                                        self.decode_step.cancel_crystalball_epoch(
                                            cb_epoch_here + 1
                                        )
                                    except Exception:
                                        pass
                                raise
                        else:
                            # CPU mock backend: snapshot state, run K steps, verify, exact rollback
                            snap_gdp = self.serialize_gdp_state_fp32_bytes()
                            k_exec = len(batch_toks)
                            logits_k = np.empty((k_exec, self.cfg.vocab_size), dtype=np.float32)
                            for i, bt in enumerate(batch_toks):
                                lg_i = self.forward_token(bt, cur_pos + i, abliterate=ablit, compute_logits=True)
                                assert lg_i is not None
                                logits_k[i] = lg_i
                            if params.temperature <= 0.0:
                                emitted = []
                                acc = 0
                                for i in range(k_exec - 1):
                                    pred_t = int(np.argmax(logits_k[i]))
                                    if pred_t == int(batch_toks[i + 1]):
                                        emitted.append(pred_t)
                                        acc += 1
                                    else:
                                        emitted.append(pred_t)
                                        break
                                else:
                                    emitted.append(int(np.argmax(logits_k[k_exec - 1])))
                            else:
                                assert exact_rng is not None
                                probs_k = np.stack(
                                    [
                                        compute_target_probs(
                                            logits_k[i],
                                            temperature=params.temperature,
                                            top_k=params.top_k,
                                            top_p=params.top_p,
                                            min_p=params.min_p,
                                        )
                                        for i in range(k_exec)
                                    ],
                                    axis=0,
                                )
                                vo = verify_stochastic_leviathan(
                                    draft_toks[: k_exec - 1], probs_k, exact_rng
                                )
                                emitted = [int(x) for x in vo.emitted_tokens]
                                acc = int(vo.accepted_draft_count)
                            if acc + 1 < k_exec:
                                self.restore_gdp_state_fp32_bytes(snap_gdp)
                                for i in range(acc + 1):
                                    self._step_cpu_mock(batch_toks[i], cur_pos + i, abliterate=ablit)

                        if (
                            cb_epoch_here
                            and self.decode_step is not None
                            and hasattr(self.decode_step, "cancel_crystalball_epoch")
                        ):
                            try:
                                if acc < len(draft_toks):
                                    # Partial acceptance: zero-I/O cancel staged
                                    # draft-tier prefetches, drain in-flight as
                                    # H1c polluted (never admitted to cache).
                                    self.decode_step.cancel_crystalball_epoch(
                                        cb_epoch_here + 1
                                    )
                                    self._cb_epoch = max(
                                        self._cb_epoch, cb_epoch_here + 1
                                    )
                                elif hasattr(
                                    self.decode_step, "commit_crystalball_epoch"
                                ):
                                    self.decode_step.commit_crystalball_epoch(
                                        cb_epoch_here
                                    )
                            except Exception:
                                pass

                        if self.draft_minmax is not None and dm_prop is not None:
                            self.draft_minmax.observe_external(
                                dm_prop,
                                executed_draft_len=k_exec - 1,
                                accepted_draft_count=acc,
                                emitted_tokens=emitted,
                                post_verify_job_id=post_job_id,
                                auto_append=True,
                            )
                        elif self.omni_suffix is not None:
                            if prop is not None:
                                self.omni_suffix.observe(
                                    prop.source, prop.match_len, k_exec - 1, acc, len(emitted)
                                )
                            self.omni_suffix.append_session(emitted)
                        elif self.suffix_spec is not None:
                            self.suffix_spec.observe(prop_match_len, k_exec - 1, acc, len(emitted))
                            self.suffix_spec.append_session(emitted)
                        if self._tlwu_dynk is not None and tlwu_used:
                            try:
                                self._tlwu_dynk.observe(acc, max(1, len(draft_toks)))
                            except Exception:
                                pass
                        stats.suffix_spec_steps += 1
                        stats.suffix_spec_drafted += (k_exec - 1)
                        stats.suffix_spec_accepted_draft += acc

                        stopped = False
                        for j_e, tok_out in enumerate(emitted):
                            if emitted_total >= max_new:
                                stopped = True
                                break
                            in_tok = batch_toks[j_e] if j_e < len(batch_toks) else cur_tok
                            self.token_history.append(in_tok)
                            cur_pos += 1
                            self.seq_len = cur_pos
                            emitted_total += 1
                            stats.completion_tokens = emitted_total
                            stats.decode_sec = time.monotonic() - t_dec0
                            self.total_tokens_decoded += 1
                            _, tot_peak = self.assert_total_ram_within_cap(tag=f"decode_spec_{emitted_total}")
                            stats.peak_rss_gib = tot_peak
                            if self.cache is not None:
                                cs = self.cache.stats()
                                stats.rls_hit_rate = cs["hit_rate"]
                                stats.rls_hits = cs["hits"]
                                stats.rls_misses = cs["misses"]
                            yield tok_out, stats
                            cur_tok = tok_out
                            if tok_out in params.stop_token_ids:
                                stopped = True
                                break
                        if stopped:
                            break
                        continue

                if not did_spec:
                    if (
                        cb_epoch_here
                        and self.decode_step is not None
                        and hasattr(self.decode_step, "cancel_crystalball_epoch")
                    ):
                        try:
                            self.decode_step.cancel_crystalball_epoch(
                                cb_epoch_here + 1
                            )
                            self._cb_epoch = max(
                                self._cb_epoch, cb_epoch_here + 1
                            )
                        except Exception:
                            pass
                    if tlwu_used and self._tlwu_dynk is not None:
                        try:
                            self._tlwu_dynk.observe(0, max(1, tlwu_draft_req))
                        except Exception:
                            pass
                    next_tok = self.step_and_sample(cur_tok, cur_pos, params, rng, abliterate=ablit)
                    if tlwu_daemon is not None:
                        _tp1 = _read_taps_bf16()
                        if _tp1 is not None:
                            _tlwu_ingest_one(_tp1)
                    if spec_on and self.draft_minmax is not None:
                        self.draft_minmax.append_session([next_tok], is_prompt=False)
                    elif spec_on and spec_engine is not None:
                        spec_engine.append_session([next_tok])
                    self.token_history.append(cur_tok)
                    cur_pos += 1
                    self.seq_len = cur_pos
                    emitted_total += 1

                    now = time.monotonic()
                    stats.completion_tokens = emitted_total
                    stats.decode_sec = now - t_dec0
                    self.total_tokens_decoded += 1

                    _, tot_peak = self.assert_total_ram_within_cap(tag=f"decode_step_{emitted_total}")
                    stats.peak_rss_gib = tot_peak
                    if self.cache is not None:
                        cs = self.cache.stats()
                        stats.rls_hit_rate = cs["hit_rate"]
                        stats.rls_hits = cs["hits"]
                        stats.rls_misses = cs["misses"]

                    yield next_tok, stats

                    if next_tok in params.stop_token_ids:
                        break
                    cur_tok = next_tok
        finally:
            if exact_rng is not None:
                exact_rng.close()

        # Update cumulative decode timer accurately
        if stats.completion_tokens > 0:
            self.total_decode_sec += stats.decode_sec

    # ------------------------------------------------------------------
    # tlwu Q3_G64 tap-fed speculative decoding (draft_mode="tlwu")
    # ------------------------------------------------------------------

    def _ensure_tlwu_daemon(self):
        """Start (or reuse) the FD-isolated XDNA2 nc16_tlwu_daemon (#1064) with
        return_hidden=True so GPU Penumbra projects real [k, 3072] BF16 hidden
        states into exact draft token IDs.

        Strictly FD-isolated: parent holds /dev/kfd only; child daemon holds
        /dev/accel/accel0 only (kfd_fds=0). Serialized with NPU prefill via
        self._npu_device_lock so prefill and tlwu never contend on accel0.
        """
        if self._tlwu_daemon is not None:
            _p = getattr(self._tlwu_daemon, "_proc", None)
            if _p is None or _p.poll() is None:
                return self._tlwu_daemon
            try:
                self._tlwu_daemon.close()
            except Exception:
                pass
            self._tlwu_daemon = None
        if self.draft_mode != "tlwu" or self.archive is None:
            return None
        if os.environ.get("NC16_TLWU_LIVE", "0") != "1":
            return None
        with self._npu_device_lock:
            if self._tlwu_daemon is not None:
                _p = getattr(self._tlwu_daemon, "_proc", None)
                if _p is None or _p.poll() is None:
                    return self._tlwu_daemon
                try:
                    self._tlwu_daemon.close()
                except Exception:
                    pass
                self._tlwu_daemon = None
            try:
                from concurrent.futures import ThreadPoolExecutor
                from .tlwu_daemon_client import (
                    TlwuDaemonClient,
                    default_model_path,
                    find_daemon_bin,
                )
                daemon_bin = find_daemon_bin()
                model_path = (
                    str(self.tlwu_bin_path)
                    if (self.tlwu_bin_path and self.tlwu_bin_path.is_file())
                    else default_model_path()
                )
                xdna_elf = REPO_ROOT / "kernels" / "npu" / "nc16_tlwu_dflash2_b16.xdna"
                hal_so = REPO_ROOT / "runtime" / "build" / "libnc16_xdna_hal.so"
                if (
                    not daemon_bin
                    or not Path(model_path).is_file()
                    or not xdna_elf.is_file()
                    or not hal_so.is_file()
                ):
                    return None
                if self._tlwu_spawner_pool is None:
                    # Persistent owner thread: Linux PR_SET_PDEATHSIG(SIGTERM) binds
                    # to the spawning *thread*, not the process, so spawning from a
                    # short-lived ThreadingHTTPServer worker kills the daemon as soon
                    # as that HTTP request finishes!
                    self._tlwu_spawner_pool = ThreadPoolExecutor(
                        max_workers=1, thread_name_prefix="tlwu-owner"
                    )
                client = TlwuDaemonClient(
                    model_path=model_path,
                    daemon_bin=daemon_bin,
                    backend="xdna2",
                    xdna_elf=str(xdna_elf),
                    hal_so=str(hal_so),
                    nc16_path=str(self.archive.path),
                    return_hidden=True,
                    strict=False,
                    ready_timeout_s=30.0,
                )
                self._tlwu_spawner_pool.submit(client.start).result()
                self._tlwu_daemon = client
                if self._tlwu_selector is None:
                    try:
                        from .tlwu_selector import MmapCandidateSelector
                        self._tlwu_selector = MmapCandidateSelector.load_optional(model_path)
                    except Exception:
                        self._tlwu_selector = None
                return self._tlwu_daemon
            except Exception as exc:
                print(
                    f"[tlwu] warning: nc16_tlwu_daemon start failed: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                return None

    def _ensure_tlwu_driver(self):
        """Lazily auto-locate + load the tlwu Q3_G64 drafter (164.85 MiB bin +
        exact bf16 CandidateSelector) and the candidate lm head, then build the
        TlwuSpeculativeDriver. torch is imported lazily inside engine/tlwu_spec.
        """
        if self._tlwu_driver is not None:
            return self._tlwu_driver
        if self.draft_mode != "tlwu":
            raise RuntimeError("tlwu driver requires draft_mode='tlwu'")
        if self.archive is None:
            raise RuntimeError("tlwu driver requires an .nc16 archive")
        from .tlwu_spec import (
            TlwuSpeculativeDriver,
            auto_locate_tlwu_q3,
            load_candidate_lm_head,
            load_tlwu_q3_drafter,
            tlwu_search_paths,
        )

        bin_path = auto_locate_tlwu_q3(
            nc16_path=self.archive.path,
            explicit_bin=self.tlwu_bin_path,
        )
        if bin_path is None:
            searched = "\n  ".join(str(p) for p in tlwu_search_paths(
                nc16_path=self.archive.path, explicit_bin=self.tlwu_bin_path
            ))
            raise FileNotFoundError(
                f"tlwu Q3_G64 drafter bin not found; searched:\n  {searched}"
            )
        drafter, hdr = load_tlwu_q3_drafter(bin_path, device="cpu")
        quant = str(hdr.get("quant_scheme", ""))
        if quant and quant != "q3_g64":
            import warnings

            warnings.warn(
                f"tlwu bin {bin_path} quant_scheme={quant!r} != 'q3_g64'",
                RuntimeWarning,
                stacklevel=2,
            )
        lm_head, exact, note = load_candidate_lm_head(
            self.archive,
            penumbra_path=self._penumbra_path,
            mode=self.tlwu_lm_head_mode,
        )
        self._tlwu_lm_head_note = note

        def _embed(tid: int):
            return self.archive.read_embedding_row_f32(int(tid))

        self._tlwu_driver = TlwuSpeculativeDriver(
            drafter,
            lm_head,
            embed_fn=_embed,
            lm_head_exact=exact,
            lm_head_note=note,
        )
        return self._tlwu_driver

    def generate_speculative(
        self,
        prompt_ids: Sequence[int],
        params: Optional[SamplingParams] = None,
        max_draft_k: Optional[int] = None,
    ) -> Iterator[Tuple[int, GenerationStats]]:
        """tlwu Q3_G64 tap-fed speculative decoding, exact greedy only.

        Loop per iteration:
          1. draft K=min(max_draft_k, remaining-1, 15) tokens from the anchor
             (current unstepped token) via the drafter, conditioned on the
             NC16_TAP_CAPTURE 5-tap context ingested so far;
          2. verify EXACTLY and SEQUENTIALLY: step the anchor, then each
             accepted draft token, through the normal K=1 decode path
             (step_token mode=GREEDY_CS), ingesting each processed token's
             read_taps() row into the drafter context; accept while
             draft[j] == target argmax[j], emit the target argmax on the
             first mismatch (correction token) and stop;
          3. if all K drafts match, emit the bonus token (target argmax after
             the last draft).

        Bit-exactness: every emitted token is the target model's own greedy
        argmax given the true prefix, so the emitted sequence is IDENTICAL to
        pure K=1 greedy. No KV/GDP rollback is needed on this path: rejected
        draft tokens are never stepped, so target state after the iteration
        equals pure K=1 state (the drafter context likewise only ever ingests
        processed - i.e. accepted - tokens; truncate_context() exists for
        callers that ingest speculatively).

        Why sequential even on v5: the native batched verify_k path
        (nc16_decode_verify_k_ex) does not capture NC16_TAP_CAPTURE taps (the
        Vk* recording functions never call MaybeCaptureTap), so a tap-fed
        drafter context would starve on native iterations. On v6.nc16 the
        native path is additionally impossible today (missing multi-token
        verify-k kernels, see engine/tlwu_spec.py V6_VERIFY_K_AUDIT). The
        sequential path is therefore the clean dispatch on all versions until
        the Vk* path grows 5-tap capture; it is bit-exact but NOT faster than
        K=1 until batched v6 verify kernels land (drafter CPU cost is added).

        Requires backend="loom_gpu" (tap capture is a GPU decode-path
        feature), draft_mode="tlwu", and params.temperature == 0.
        """
        if self.draft_mode != "tlwu":
            raise RuntimeError(
                "generate_speculative requires draft_mode='tlwu' "
                f"(got {self.draft_mode!r})"
            )
        if self.backend != "loom_gpu" or self.decode_step is None:
            raise RuntimeError(
                "generate_speculative requires backend='loom_gpu' with a live "
                "decode_step (NC16_TAP_CAPTURE taps come from the GPU decode path)"
            )
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")
        params = params or SamplingParams()
        if params.temperature > 0.0:
            raise ValueError(
                "generate_speculative is exact-greedy only (temperature must be 0); "
                "stochastic acceptance is not wired for tlwu mode"
            )
        if not self.tap_capture:
            raise RuntimeError(
                "generate_speculative requires tap_capture (draft_mode='tlwu' "
                "forces it on loom_gpu at init)"
            )

        from .tlwu_spec import BLOCK as TLWU_BLOCK

        driver = self._ensure_tlwu_driver()
        max_k = max(1, min(int(max_draft_k or self.tlwu_max_draft_k), TLWU_BLOCK - 1))
        max_new = int(params.max_tokens)
        ablit = bool(params.abliterate and self.abliteration is not None)

        stats = GenerationStats(
            prompt_tokens=len(prompt_ids),
            suffix_spec_active=True,
        )
        stats.prefill_mode = "tlwu_tap_prefill"

        # 1. prefill prompt_ids[:-1] through the normal decode path, ingesting
        # every processed token's 5-tap row into the drafter context.
        self.reset_state()
        driver.reset()
        t0 = time.monotonic()
        for pos, tid in enumerate(prompt_ids[:-1]):
            self.decode_step.step_token(
                token_id=int(tid),
                token_pos=int(pos),
                abliterate=ablit,
                mode=NC16_DECODE_GREEDY_CS,
                cs_margin=-1e-4,
            )
            x, _r, _m = self.decode_step.read_taps()
            driver.ingest_taps(x, pos)
        stats.prefill_sec = time.monotonic() - t0
        self.token_history = list(prompt_ids[:-1])
        self.seq_len = len(prompt_ids) - 1

        # 2. speculative decode loop (exact sequential verify).
        cur_tok = int(prompt_ids[-1])
        cur_pos = len(prompt_ids) - 1
        emitted_total = 0
        t_dec0 = time.monotonic()

        def _step_and_ingest(tok: int, pos: int) -> int:
            """Step one token through the K=1 path; ingest its taps; return the
            target's greedy argmax for the next position."""
            out, _used_full, _s_ids, _s_lgs = self.decode_step.step_token(
                token_id=int(tok),
                token_pos=int(pos),
                abliterate=ablit,
                mode=NC16_DECODE_GREEDY_CS,
                cs_margin=-1e-4,
            )
            x, _r, _m = self.decode_step.read_taps()
            driver.ingest_taps(x, pos)
            return int(out)

        try:
            while emitted_total < max_new:
                remaining = max_new - emitted_total
                k = min(max_k, remaining - 1)
                if k < 1:
                    # fewer than 2 tokens left: plain K=1 tail
                    next_tok = _step_and_ingest(cur_tok, cur_pos)
                    self.token_history.append(cur_tok)
                    cur_pos += 1
                    self.seq_len = cur_pos
                    emitted_total += 1
                    stats.completion_tokens = emitted_total
                    stats.decode_sec = time.monotonic() - t_dec0
                    self.total_tokens_decoded += 1
                    yield next_tok, stats
                    if next_tok in params.stop_token_ids:
                        break
                    cur_tok = next_tok
                    continue

                drafts = driver.draft(cur_tok, cur_pos, k)
                if len(drafts) != k:
                    raise RuntimeError(
                        f"tlwu drafter returned {len(drafts)} tokens, expected {k}"
                    )

                # exact sequential verify (see docstring: rollback-free)
                y = _step_and_ingest(cur_tok, cur_pos)
                acc = 0
                emitted_iter: List[int] = []
                for j, d in enumerate(drafts):
                    if int(d) == y:
                        acc += 1
                        emitted_iter.append(y)
                        y = _step_and_ingest(int(d), cur_pos + 1 + j)
                    else:
                        emitted_iter.append(y)  # correction token
                        break
                else:
                    emitted_iter.append(y)  # bonus token (all drafts accepted)

                stats.suffix_spec_steps += 1
                stats.suffix_spec_drafted += k
                stats.suffix_spec_accepted_draft += acc

                # stepped inputs this iteration: anchor + accepted drafts
                # (len(emitted_iter) == steps taken == acc + 1)
                inputs = [cur_tok] + [int(d) for d in drafts[:acc]]
                self.token_history.extend(inputs)
                cur_pos += len(emitted_iter)
                self.seq_len = cur_pos
                new_cur_tok = emitted_iter[-1]

                stopped = False
                for tok_out in emitted_iter:
                    if emitted_total >= max_new:
                        stopped = True
                        break
                    emitted_total += 1
                    stats.completion_tokens = emitted_total
                    stats.decode_sec = time.monotonic() - t_dec0
                    self.total_tokens_decoded += 1
                    _, tot_peak = self.assert_total_ram_within_cap(
                        tag=f"tlwu_spec_{emitted_total}"
                    )
                    stats.peak_rss_gib = tot_peak
                    if self.cache is not None:
                        cs = self.cache.stats()
                        stats.rls_hit_rate = cs["hit_rate"]
                        stats.rls_hits = cs["hits"]
                        stats.rls_misses = cs["misses"]
                    yield tok_out, stats
                    if tok_out in params.stop_token_ids:
                        stopped = True
                        break
                cur_tok = new_cur_tok
                if stopped:
                    break
        finally:
            if stats.completion_tokens > 0:
                self.total_decode_sec += stats.decode_sec

    def health_snapshot(self) -> dict:
        cache_st = self.cache.stats() if self.cache is not None else {}
        kv_st = self.kv_pager.stats() if self.kv_pager is not None else {}
        ckpt_st = self.ckpt_store.stats() if self.ckpt_store is not None else {}
        uring_st = self.archive.uring.stats() if (self.archive and self.archive.uring) else {}
        sensors = read_gpu_sensors()
        tok_s = (
            self.total_tokens_decoded / self.total_decode_sec
            if self.total_decode_sec > 0
            else 0.0
        )
        mem = self.memory_budget_breakdown()
        suf_st = dataclasses.asdict(self.suffix_spec.stats()) if self.suffix_spec is not None else {}
        dm_st = self.draft_minmax.stats() if self.draft_minmax is not None else {}
        return {
            "status": "ok",
            "backend": self.backend,
            "model": "NemoChonk-Nano-95B-A7B",
            "nc16_version": self.archive.version if self.archive is not None else 0,
            "sublayers": self.cfg.n_sublayers,
            "k_decode": self.vk_max_k if self.enable_suffix_spec else 1,
            "draft_mode": self.draft_mode,
            "suffix_spec_enabled": self.enable_suffix_spec,
            "suffix_spec": suf_st,
            "draft_minmax": dm_st,
            "mtp_enabled": False,
            "rss_gib": mem["live_total_gib"],
            "vm_rss_gib": mem["vm_rss_gib"],
            "hal_gpu_gib": mem["hal_device_bo_gib"],
            "peak_rss_gib": mem["peak_total_gib"],
            "rss_cap_gib": self.max_rss_gib,
            "memory_breakdown": mem,
            "rls_policy": "v5_dual_ema_rls" if self.use_v5_rls_cache else "v3_ema_rls",
            "rls_hit_rate": round(float(cache_st.get("hit_rate", 0.0)), 4),
            "rls_cache": cache_st,
            "rls_ram_mib": mem["rls_persistent_mib"],
            "rls_working_set_mib": mem["rls_working_set_mib"],
            "resident_expert_slots": mem["slab_slots"],
            "decode_tok_s": round(tok_s, 3),
            "total_tokens_decoded": self.total_tokens_decoded,
            "gdp_checkpoints": ckpt_st.get("num_checkpoints", 0),
            "gdp_checkpoint_stats": ckpt_st,
            "warm_prefill": self.warm_prefill_stats(),
            "kv_pager": kv_st,
            "io_uring": uring_st,
            "cpp_decode": self.decode_step.perf_stats() if self.decode_step is not None else {},
            "slab_direct_io_safe": bool(self.slab_pool_buf.is_direct_io_safe) if self.slab_pool_buf else False,
            "penumbra_lm_head_enabled": bool(self._penumbra_buf is not None),
            "lm_head_cs_enabled": bool(
                (self._penumbra_buf is not None) or (self.enable_lm_head_cs and self._cs_buf is not None)
            ),
            "abliteration_loaded": self.abliteration is not None,
            "abliteration_bytes": self.abliteration.total_bytes if self.abliteration else 0,
            "v7_wide_active": self.v7_wide_active(),
            "verify_k_cap": self.vk_max_k,
            "crystalball_active": self.crystalball_head is not None,
            "tlwu_daemon_pid": (
                self._tlwu_daemon.pid
                if (
                    self._tlwu_daemon is not None
                    and (
                        getattr(self._tlwu_daemon, "_proc", None) is None
                        or self._tlwu_daemon._proc.poll() is None
                    )
                )
                else None
            ),
            "gdp_ring_enabled": bool(self.enable_gdp_ring),
            "npu_prefill_mode": self.npu_driver.mode,
            "dpm_level": sensors["dpm_level"],
            "gpu_busy_percent": sensors["gpu_busy_percent"],
        }
