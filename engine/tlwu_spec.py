"""tlwu Q3_G64 speculative drafting wire for NemoChonkEngine (v5 + v6 .nc16).

CPU-only module (torch + engine.dflash2_drafter are imported lazily inside
functions so engine/model_engine.py stays importable on torch-less pythons):

  - auto-locates and loads the tlwu Q3_G64 drafter (dflash2_tlwu_q3.bin,
    164.85 MiB, DF2P0001 v1, 78 tensors) plus the exact bf16 CandidateSelector
    from model.safetensors, mirroring tests/tlwu_eval_al.py build_variant
    ("q3_g64") semantics.
  - feeds NC16_TAP_CAPTURE 5-taps (x_norm at sublayers [5,21,39,57] + final
    readout 72, i.e. TLWU_TARGET_LAYER_IDS) into the drafter context KV.
  - drafts K=4/8/16 token chains (block-16 causal forward_block +
    CandidateSelector greedy walk against the target lm head).
  - verifies drafts with exact greedy acceptance. On v6.nc16 the multi-token
    GPU verify-k kernels are MISSING (see V6_VERIFY_K_AUDIT), so verification
    uses the exact sequential K=1 path, which is bit-exact by construction and
    needs no KV/GDP rollback: rejected draft tokens are simply never stepped,
    so target state after the iteration is identical to pure K=1 greedy.

The candidate lm head is used ONLY to propose draft tokens; acceptance always
compares against the target model's own argmax, so an approximate (Penumbra
Q4 screen) candidate head can change draft quality but never output correctness.
"""

from __future__ import annotations

import ctypes
import dataclasses
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import DEFAULT_NC16_PATH, REPO_ROOT

TLWU_DIR_NAME = "dflash2-tlwu"
TLWU_Q3_BIN_NAME = "dflash2_tlwu_q3.bin"
TLWU_SELECTOR_NAME = "model.safetensors"
MASK_TOKEN_ID = 999
BLOCK = 16
TOP_K = 32
TLWU_TAP_SUBLAYERS = (5, 21, 39, 57)
TLWU_FINAL_READOUT_LAYER = 72
TAP_SLOTS = 5
TAP_DIM = 3072

# ---------------------------------------------------------------------------
# v6 verify-k dispatch audit (source-verified at 071000c, CPU-only)
# ---------------------------------------------------------------------------
# Every entry was verified by reading runtime/nc16_decode_step.cc +
# kernels/gpu/*.loom at commit 071000c; no GPU was opened. "missing" means no
# multi-token (K>1) .loom verify kernel exists AND the C++ dispatch cannot
# batched-verify that component on v6 today.
V6_VERIFY_K_AUDIT: Tuple[Dict[str, str], ...] = (
    {
        "component": "dense linear (attention/ffn w1, gate, down)",
        "codec": "SHK2_4W (NC16_CODEC_BF16_SHK2_4W=5)",
        "k1_kernel": "sfc_bf16_shk2_gemv (nc16_sfc_bf16.loom:3890)",
        "multi_token_kernel": "",
        "status": "missing",
        "note": (
            "DispatchDenseLinearEx:2996-3028 re-dispatches the K=1 gemv with "
            "grid.y=n_tokens; no dedicated K=4/8/16 verify export exists and "
            "per-token x indexing inside the kernel is unverified (no GPU access)."
        ),
    },
    {
        "component": "dense/shared w2",
        "codec": "DWZ-48 (NC16_CODEC_BF16_DWZ48=10)",
        "k1_kernel": "nc16_dwz48_w2_zskip (nc16_dense_w2_zskip.loom:1567)",
        "multi_token_kernel": "",
        "status": "missing",
        "note": (
            "DispatchDenseLinearEx:3055-3065 hard-rejects n_tokens != 1 "
            "('v6 DWZ-48 dense w2: n_tokens must be 1'); the real v6 model "
            "stores dense/shared w2 as DWZ-48, so verify_k K>1 fails at runtime."
        ),
    },
    {
        "component": "routed expert w1/w2",
        "codec": "HUF_PAIR (codecs 6/7/8, NC16_SLAB_FLAG_V6_HUF_PAIR_*)",
        "k1_kernel": "nc16_k1_huf_pair_w1_batch / nc16_k1_huf_pair_w2_zskip_batch "
                     "(nc16_sfc_mxfp4.loom:5035/5227, grid.z=n_tokens=1)",
        "multi_token_kernel": "",
        "status": "missing",
        "note": (
            "VkDispatchUniqueExpertsW1W2 (nc16_decode_step.cc:7640) has only a "
            "v5 branch (IsV5Slab) and a legacy v3 W2_RAW_KM fallback; there is "
            "no IsV6Slab/HUF_PAIR branch, so v6 slabs fall into the v3 path and "
            "error with 'missing nc16_mxfp4_w1_verify_k / w2_raw_verify_k kernels' "
            "or misdispatch."
        ),
    },
    {
        "component": "e8m0 expert scales",
        "codec": "E8M0_SC8 (NC16_V6_TBL_CODEC_E8M0_SC8=3)",
        "k1_kernel": "nc16_k1_e8m0_v5_batch + nc16_v6_transpose_w2_scales",
        "multi_token_kernel": "",
        "status": "missing",
        "note": (
            "Scale decode rides inside the expert dispatch above; no standalone "
            "v6 E8M0_SC8 verify kernel exists in nc16_verify_k*.loom."
        ),
    },
    {
        "component": "lm_head",
        "codec": "Penumbra (NC16_CODEC_PENUMBRA_LMHEAD=9)",
        "k1_kernel": "nc16_penumbra_* (nc16_penumbra_lmhead.loom)",
        "multi_token_kernel": "",
        "status": "missing",
        "note": (
            "VkRecordFinalReadoutAndLmHead:8485-8492 selects vk_lmh_screen_k4/8/16, "
            "which are the v5 Q4_G128 CS screen kernels (nc16_verify_k.loom), not "
            "Penumbra bitplane kernels; the pen_eval_* fallback path exists but no "
            "dedicated multi-token Penumbra verify export is wired."
        ),
    },
)

_V6_MISSING_SUMMARY = tuple(
    f"{e['component']} [{e['codec']}]" for e in V6_VERIFY_K_AUDIT if e["status"] == "missing"
)


@dataclasses.dataclass(frozen=True)
class VerifyDispatch:
    """Resolved verify-k dispatch for one archive version."""

    archive_version: int
    mode: str  # "native" (batched GPU verify_k) | "sequential" (exact K=1 loop)
    missing_kernels: Tuple[str, ...]
    notes: Tuple[str, ...]

    @property
    def native_available(self) -> bool:
        return self.mode == "native"


def resolve_verify_dispatch(archive_version: Optional[int]) -> VerifyDispatch:
    """Map an .nc16 archive version to its verify-k dispatch mode.

    v2/v3: native (kernels/gpu/nc16_verify_k.loom K=4/8/16 exports, wired in
      DispatchDenseLinearEx + VkDispatchUniqueExpertsW1W2 legacy branch).
    v5:    native (kernels/gpu/nc16_verify_k_v5.loom exports, IsV5Slab branch).
    v6:    sequential fallback - every v6 component is flagged in
      V6_VERIFY_K_AUDIT; the exact sequential K=1 path is bit-exact by
      construction (rejected drafts are never stepped).
    """
    v = int(archive_version) if archive_version is not None else 0
    if v in (2, 3):
        return VerifyDispatch(v, "native", (), ("nc16_verify_k.loom K=4/8/16 exports wired",))
    if v == 5:
        return VerifyDispatch(v, "native", (), ("nc16_verify_k_v5.loom K=4/8/16 exports wired",))
    if v == 6:
        return VerifyDispatch(
            v,
            "native",
            (),
            ("nc16_verify_k_v6.loom 1x-weight-read K=4/8/16 exports wired",),
        )
    if v == 7:
        return VerifyDispatch(
            v,
            "native",
            (),
            ("nc16_v7_wide_bitstream.loom + nc16_verify_k_v6.loom b128 K=4/8/16 exports wired",),
        )
    return VerifyDispatch(
        v,
        "sequential",
        (),
        (f"unknown archive version {v}; conservative sequential fallback",),
    )


# ---------------------------------------------------------------------------
# tlwu Q3_G64 drafter auto-location + loading
# ---------------------------------------------------------------------------

def auto_locate_tlwu_q3(
    nc16_path: Optional[str | Path] = None,
    explicit_bin: Optional[str | Path] = None,
    explicit_dir: Optional[str | Path] = None,
) -> Optional[Path]:
    """Resolve the tlwu Q3_G64 bin path. Search order (first existing wins):

    1. explicit_bin
    2. explicit_dir / dflash2_tlwu_q3.bin
    3. <nc16 parent>/dflash2-tlwu/dflash2_tlwu_q3.bin
    4. <repo>/models/dflash2-tlwu/dflash2_tlwu_q3.bin
    5. <DEFAULT_NC16_PATH parent>/dflash2-tlwu/dflash2_tlwu_q3.bin

    Returns None when nothing exists (caller raises with the searched list).
    """
    candidates: List[Path] = []
    if explicit_bin:
        candidates.append(Path(explicit_bin))
    if explicit_dir:
        candidates.append(Path(explicit_dir) / TLWU_Q3_BIN_NAME)
    if nc16_path:
        candidates.append(Path(nc16_path).resolve().parent / TLWU_DIR_NAME / TLWU_Q3_BIN_NAME)
    candidates.append(REPO_ROOT / "models" / TLWU_DIR_NAME / TLWU_Q3_BIN_NAME)
    candidates.append(Path(DEFAULT_NC16_PATH).resolve().parent / TLWU_DIR_NAME / TLWU_Q3_BIN_NAME)
    for c in candidates:
        if c.is_file():
            return c
    return None


def tlwu_search_paths(
    nc16_path: Optional[str | Path] = None,
    explicit_bin: Optional[str | Path] = None,
    explicit_dir: Optional[str | Path] = None,
) -> List[Path]:
    """The exact candidate list auto_locate_tlwu_q3 searches (for error msgs)."""
    candidates: List[Path] = []
    if explicit_bin:
        candidates.append(Path(explicit_bin))
    if explicit_dir:
        candidates.append(Path(explicit_dir) / TLWU_Q3_BIN_NAME)
    if nc16_path:
        candidates.append(Path(nc16_path).resolve().parent / TLWU_DIR_NAME / TLWU_Q3_BIN_NAME)
    candidates.append(REPO_ROOT / "models" / TLWU_DIR_NAME / TLWU_Q3_BIN_NAME)
    candidates.append(Path(DEFAULT_NC16_PATH).resolve().parent / TLWU_DIR_NAME / TLWU_Q3_BIN_NAME)
    return candidates


def load_tlwu_q3_drafter(
    bin_path: str | Path,
    selector_safetensors: Optional[str | Path] = None,
    device: str = "cpu",
):
    """Load the tlwu Q3_G64 drafter exactly like tests/tlwu_eval_al.py
    build_variant("q3_g64"): unpack dflash2_tlwu_q3.bin via
    load_dflash2_pruned_bin, then attach the shared exact bf16
    CandidateSelector from model.safetensors (the packed bin excludes it).

    Returns (DFlash2Drafter, header_dict). torch is imported lazily here.
    """
    import torch  # lazy: keeps module importable without torch

    from .dflash2_drafter import DFlash2Drafter, load_dflash2_pruned_bin

    bin_path = Path(bin_path)
    dr, hdr = load_dflash2_pruned_bin(bin_path, device=device)
    sel_path = Path(selector_safetensors) if selector_safetensors else bin_path.parent / TLWU_SELECTOR_NAME
    sel: Dict[str, "torch.Tensor"] = {}
    if sel_path.is_file():
        from safetensors import safe_open

        with safe_open(str(sel_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("candidate_selector."):
                    sel[k] = f.get_tensor(k)
    w = dr.clone_weights(include_selector=False)
    w.update(sel)
    drafter = DFlash2Drafter(dr.cfg, w, device=device, dtype=torch.bfloat16)
    return drafter, hdr


# ---------------------------------------------------------------------------
# candidate lm head (draft proposal only; acceptance is always target-exact)
# ---------------------------------------------------------------------------

def topk_logits(lm_head, h, k: int = TOP_K, chunk: int = 32768):
    """Exact top-k token ids + raw logits for h [S, hidden] against lm_head.

    lm_head may be a torch.Tensor [vocab, hidden] or any object exposing
    .topk_rows(h_float, k) -> (ids, values) (e.g. PenumbraScreenLmHead).
    """
    import torch

    if hasattr(lm_head, "topk_rows"):
        return lm_head.topk_rows(h, k)
    hf = h.float()
    S = hf.shape[0]
    vocab = lm_head.shape[0]
    best_v = torch.full((S, k), -float("inf"))
    best_i = torch.zeros((S, k), dtype=torch.long)
    for c0 in range(0, vocab, chunk):
        c1 = min(vocab, c0 + chunk)
        lg = hf @ lm_head[c0:c1].float().t()
        v, i = torch.topk(lg, k=min(k, c1 - c0), dim=-1)
        allv = torch.cat([best_v, v], dim=-1)
        alli = torch.cat([best_i, i + c0], dim=-1)
        best_v, idx = torch.topk(allv, k=k, dim=-1)
        best_i = torch.gather(alli, -1, idx)
    return best_i, best_v


class PenumbraScreenLmHead:
    """Penumbra Phase-A Q4_G128 screen as a chunked cpu candidate lm head.

    Holds the packed q4 nibbles + fp16 scales (~413 MiB for 262144x3072) and
    dequantizes row chunks on demand, so full-vocab topk never materializes a
    3.2 GiB f32 matrix. APPROXIMATE (screen only, no bf16 residual): fine for
    draft candidate proposal, never used for acceptance.
    """

    def __init__(self, penumbra_path: str | Path, row_chunk: int = 4096) -> None:
        from .dflash2_drafter import load_penumbra_q4_g128_lm_head

        self.q4_nib, self.q4_scale, self.vocab, self.hidden = load_penumbra_q4_g128_lm_head(
            Path(penumbra_path)
        )
        self.row_chunk = int(row_chunk)

    def topk_rows(self, h, k: int = TOP_K):
        import torch

        from .dflash2_drafter import dequant_penumbra_q4_to_f32_rows

        hf = h.float()
        S = hf.shape[0]
        best_v = torch.full((S, k), -float("inf"))
        best_i = torch.zeros((S, k), dtype=torch.long)
        for r0 in range(0, self.vocab, self.row_chunk):
            r1 = min(self.vocab, r0 + self.row_chunk)
            rows = np.arange(r0, r1, dtype=np.int64)
            w = dequant_penumbra_q4_to_f32_rows(
                self.q4_nib, self.q4_scale, self.vocab, self.hidden, row_indices=rows
            )
            wt = torch.from_numpy(w)  # [r1-r0, hidden] f32
            lg = hf @ wt.t()
            v, i = torch.topk(lg, k=min(k, r1 - r0), dim=-1)
            allv = torch.cat([best_v, v], dim=-1)
            alli = torch.cat([best_i, i + r0], dim=-1)
            best_v, idx = torch.topk(allv, k=k, dim=-1)
            best_i = torch.gather(alli, -1, idx)
        return best_i, best_v


def _load_exact_bf16_lm_head_via_repack(archive, repo_root: Path):
    """Decode output.weight to exact bf16 via libnc16_npu_repack.so
    (nc16_repack_decode_dense_bf16_mt): pure host file decode, no GPU/NPU
    device opened. Mirrors tests/tlwu_eval_al.py load_exact_lm_head.
    Returns a torch.Tensor [vocab, hidden] bf16, or None when unavailable."""
    import torch

    td = archive.dense_toc.get("output.weight")
    if td is None:
        return None
    shape = [int(td.shape[i]) for i in range(int(td.ndim))]
    if len(shape) != 2:
        return None
    vocab, hidden = int(shape[0]), int(shape[1])
    if int(td.dtype) != 1:  # NC16_DTYPE_BF16
        return None
    so = Path(repo_root) / "runtime" / "build" / "libnc16_npu_repack.so"
    if not so.is_file():
        return None
    lib = ctypes.CDLL(str(so))
    lib.nc16_repack_open.restype = ctypes.c_void_p
    lib.nc16_repack_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.nc16_repack_decode_dense_bf16_mt.restype = ctypes.c_int
    lib.nc16_repack_decode_dense_bf16_mt.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.nc16_repack_last_error.restype = ctypes.c_char_p
    lib.nc16_repack_close.argtypes = [ctypes.c_void_p]
    ctx = lib.nc16_repack_open(str(archive.path).encode(), 16, 0)
    if not ctx:
        raise RuntimeError(f"nc16_repack_open failed: {lib.nc16_repack_last_error()!r}")
    try:
        u16 = np.empty(vocab * hidden, dtype=np.uint16)
        out_n = ctypes.c_uint32(0)
        out_k = ctypes.c_uint32(0)
        rc = lib.nc16_repack_decode_dense_bf16_mt(
            ctx,
            b"output.weight",
            u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            vocab * hidden,
            ctypes.byref(out_n),
            ctypes.byref(out_k),
        )
        if rc != 0:
            raise RuntimeError(
                f"nc16_repack_decode_dense_bf16_mt failed: {lib.nc16_repack_last_error()!r}"
            )
        if (int(out_n.value), int(out_k.value)) != (vocab, hidden):
            raise RuntimeError("repack lm_head shape mismatch")
    finally:
        lib.nc16_repack_close(ctx)
    return torch.from_numpy(u16).view(torch.bfloat16).reshape(vocab, hidden)


def load_candidate_lm_head(
    archive,
    penumbra_path: Optional[str | Path] = None,
    mode: str = "auto",
    repo_root: Optional[str | Path] = None,
):
    """Build the candidate lm head for draft proposal.

    mode="auto": v5 (or any archive with a repack-decodable output.weight)
      -> exact bf16 via libnc16_npu_repack.so when built, else Penumbra screen;
      v6 (Penumbra lm_head) -> Penumbra Q4 screen (approximate, draft-only).
    mode="exact": require the exact bf16 decode (raises when unavailable).
    mode="screen": require the Penumbra Q4 screen.

    Returns (lm_head, exact: bool, note: str). The head is used ONLY to
    propose draft candidates; acceptance compares against the target's own
    argmax, so exactness here affects draft quality, never correctness.
    """
    repo_root = Path(repo_root) if repo_root else REPO_ROOT
    is_v6 = bool(getattr(archive, "is_v6_or_v7", getattr(archive, "is_v6", False)))
    pen_path = Path(penumbra_path) if penumbra_path else None
    if pen_path is None and is_v6:
        sidecar = getattr(archive, "v6_lmhead_sidecar_path", None)
        if callable(sidecar):
            pen_path = sidecar()
    if pen_path is None:
        cand = Path(str(archive.path) + ".penumbra")
        if cand.is_file():
            pen_path = cand

    if mode in ("auto", "exact") and not is_v6:
        head = _load_exact_bf16_lm_head_via_repack(archive, repo_root)
        if head is not None:
            return head, True, "exact bf16 output.weight via libnc16_npu_repack.so"
        if mode == "exact":
            raise RuntimeError("exact lm_head requested but repack decode unavailable")
    if mode == "exact":
        raise RuntimeError("exact lm_head requested but archive is v6 (Penumbra)")

    if pen_path is None or not Path(pen_path).is_file():
        raise FileNotFoundError(
            f"no candidate lm head available: repack decode unavailable and no "
            f".penumbra sidecar found (looked at {pen_path})"
        )
    head = PenumbraScreenLmHead(pen_path)
    return head, False, (
        f"approximate Penumbra Q4_G128 screen from {pen_path} (draft proposal "
        f"only; acceptance stays target-exact)"
    )


# ---------------------------------------------------------------------------
# tap-fed speculative driver
# ---------------------------------------------------------------------------

class TlwuSpeculativeDriver:
    """Owns the tlwu drafter + candidate head + embedding cache and turns
    NC16_TAP_CAPTURE read_taps() rows into draft chains.

    Context contract (mirrors tests/tlwu_eval_al.py eval_capture): tap row i
    aligns with sequence position i (token seq[i]); the anchor token's own taps
    are NOT yet ingested when drafting from it - the anchor embedding is passed
    directly as query row 0.
    """

    def __init__(
        self,
        drafter,
        lm_head,
        embed_fn: Callable[[int], "object"],
        mask_token_id: int = MASK_TOKEN_ID,
        block: int = BLOCK,
        top_k: int = TOP_K,
        lm_head_exact: bool = False,
        lm_head_note: str = "",
    ) -> None:
        import torch

        self.drafter = drafter
        self.lm_head = lm_head
        self.embed_fn = embed_fn
        self.mask_token_id = int(mask_token_id)
        self.block = int(block)
        self.top_k = int(top_k)
        self.lm_head_exact = bool(lm_head_exact)
        self.lm_head_note = lm_head_note
        # tap row width follows the drafter hidden size (3072 for the real
        # tlwu checkpoint; smaller for tiny test configs)
        self.tap_dim = int(getattr(getattr(drafter, "cfg", None), "hidden_size", TAP_DIM) or TAP_DIM)
        self._emb_cache: Dict[int, "object"] = {}
        self._mask_emb = None
        self._ctx_len = 0
        self._torch = torch

    # -- context state ----------------------------------------------------

    @property
    def context_len(self) -> int:
        return self._ctx_len

    def reset(self) -> None:
        self.drafter.reset_kv()
        self._ctx_len = 0

    def ingest_taps(self, xnorm: np.ndarray, position: int) -> None:
        """Ingest one read_taps() xnorm row [5, tap_dim] f32 at sequence position."""
        torch = self._torch
        x = np.asarray(xnorm, dtype=np.float32)
        if x.shape != (TAP_SLOTS, self.tap_dim):
            raise ValueError(f"xnorm shape {x.shape} != ({TAP_SLOTS}, {self.tap_dim})")
        taps_concat = torch.from_numpy(x.reshape(1, TAP_SLOTS * self.tap_dim)).to(torch.bfloat16)
        self.drafter.ingest_context_taps(taps_concat, torch.tensor([int(position)]))
        self._ctx_len += 1

    def truncate_context(self, keep_len: int) -> None:
        """Rollback the drafter context KV to keep_len rows (rejected suffix)."""
        self.drafter.truncate_context_kv(int(keep_len))
        self._ctx_len = int(keep_len)

    # -- drafting ----------------------------------------------------------

    def _emb(self, token_id: int):
        if token_id not in self._emb_cache:
            row = self.embed_fn(int(token_id))
            self._emb_cache[int(token_id)] = self._torch.from_numpy(
                np.asarray(row, dtype=np.float32).copy()
            ).to(self._torch.bfloat16)
        return self._emb_cache[int(token_id)]

    def draft(self, anchor_token_id: int, anchor_pos: int, k: int) -> List[int]:
        """Draft a k-token greedy chain after anchor_token_id at anchor_pos.

        Block-16 causal forward_block over [emb(anchor), mask x (block-1)]
        conditioned on the ingested context taps; candidates come from the
        candidate lm head top-k + CandidateSelector greedy walk.
        """
        torch = self._torch
        k = int(k)
        if k < 1 or k > self.block - 1:
            raise ValueError(f"k={k} outside 1..{self.block - 1}")
        if self._mask_emb is None:
            self._mask_emb = self._emb(self.mask_token_id)
        q_emb = torch.stack([self._emb(anchor_token_id)] + [self._mask_emb] * (self.block - 1))
        q_pos = torch.arange(int(anchor_pos), int(anchor_pos) + self.block)
        h_out = self.drafter.forward_block(q_emb, q_pos)
        h_sample = h_out[1 : k + 1]
        cand_ids, unary = topk_logits(self.lm_head, h_sample, k=self.top_k)
        chosen, _probs = self.drafter.select_candidates_greedy(
            h_sample, cand_ids, unary, int(anchor_token_id)
        )
        return [int(t) for t in chosen[:k]]

    def close(self) -> None:
        self._emb_cache.clear()
        self._mask_emb = None


# ---------------------------------------------------------------------------
# slot-4 tap parity validation
# ---------------------------------------------------------------------------

def validate_slot4_parity(
    xnorm_slot4: np.ndarray,
    lm_head,
    next_token_ids: Sequence[int],
    positions: Optional[Sequence[int]] = None,
    row_chunk: int = 4096,
    dim: int = TAP_DIM,
) -> Dict[str, object]:
    """Slot-4 (final readout) tap parity: argmax(slot4 @ lm_head.T) must equal
    the target's next greedy token at each checked position.

    xnorm_slot4: [M, dim] f32 slot-4 rows (read_taps()[0][4]).
    next_token_ids: seq[i+1] for each row i (the token the target actually
      generated next; only generated positions are meaningful).
    positions: optional row indices to check (default: all rows).
    lm_head: torch.Tensor or PenumbraScreenLmHead (screen => approximate parity).

    Returns {checked, match, rate, exact_head}.
    """
    import torch

    x = np.asarray(xnorm_slot4, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != dim:
        raise ValueError(f"xnorm_slot4 shape {x.shape} != [M, {dim}]")
    idx = list(range(x.shape[0])) if positions is None else [int(p) for p in positions]
    exact_head = not hasattr(lm_head, "topk_rows")
    match = 0
    checked = 0
    h_all = torch.from_numpy(x).float()
    for c0 in range(0, len(idx), row_chunk):
        chunk_idx = idx[c0 : c0 + row_chunk]
        h = h_all[chunk_idx]
        if hasattr(lm_head, "topk_rows"):
            ids, _v = lm_head.topk_rows(h, k=1)
            am = ids[:, 0].cpu().numpy()
        else:
            lg = h @ lm_head.float().t()
            am = torch.argmax(lg, dim=-1).cpu().numpy()
        for row_i, a in zip(chunk_idx, am):
            if row_i + 1 >= len(next_token_ids):
                continue
            checked += 1
            if int(a) == int(next_token_ids[row_i + 1]):
                match += 1
    return {
        "checked": checked,
        "match": match,
        "rate": (match / checked) if checked else 0.0,
        "exact_head": exact_head,
    }


# ---------------------------------------------------------------------------
# PEARL spec-glue hook (engine/pearl_spec.py; stdlib-only, imported lazily so
# this module's import cost and numpy/torch requirements are unchanged)
# ---------------------------------------------------------------------------


def create_pearl_spec_loop(
    client,
    tap_hidden_fn,
    *,
    verify_backend,
    omnisuffix_drafter=None,
    dynk=None,
    causal_cut=None,
    h1c=None,
    eos_id=None,
    default_k: int = 4,
    max_k: int = 16,
    overlap: bool = True,
    overlap_mode: str = "deferred",
    hybrid_min_conf: float = 0.0,
):
    """Wire a TlwuDaemonClient (#1060/#1064 NPU drafter IPC) plus optional
    OmniSuffix / DynK / CausalCut / H1c controllers into an
    engine.pearl_spec.PearlSpecLoop.

    tap_hidden_fn(context) must return the NC16_TAP_CAPTURE tap rows for the
    context (<= 8 taps of 6,144 B bf16 each). verify_backend is the exact
    greedy VerifyBackend (#1068 GPU batched verify-K, or the sequential K=1
    exact path from resolve_verify_dispatch). Returns the configured loop;
    call loop.run(prompt, max_tokens) to generate bit-exact greedy tokens.
    """
    from .pearl_spec import (
        HybridDraftBackend,
        OmniSuffixDraftBackend,
        PearlSpecLoop,
        TlwuDaemonDraftBackend,
    )

    tlwu_backend = TlwuDaemonDraftBackend(client, tap_hidden_fn)
    if omnisuffix_drafter is not None:
        draft = HybridDraftBackend(
            OmniSuffixDraftBackend(omnisuffix_drafter),
            tlwu_backend,
            min_conf=hybrid_min_conf,
        )
    else:
        draft = tlwu_backend
    return PearlSpecLoop(
        draft,
        verify_backend,
        dynk=dynk,
        causal_cut=causal_cut,
        h1c=h1c,
        eos_id=eos_id,
        default_k=default_k,
        max_k=max_k,
        overlap=overlap,
        overlap_mode=overlap_mode,
    )
