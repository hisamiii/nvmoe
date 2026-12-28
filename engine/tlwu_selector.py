"""Zero-torch mmap'd CandidateSelector for DFlash2 / TLWU speculative drafting.

Reads `candidate_selector.hidden_projection.weight` ([256, 3072] BF16, 1.5 MiB)
into float32 and mmaps `candidate_selector.predecessor_codebook` ([262144, 256]
BF16) and `candidate_selector.successor_codebook` ([262144, 256] BF16) directly
from `models/dflash2-tlwu/model.safetensors`. Because only the ~32 candidate
rows per draft token are touched, live RSS stays < 15 MiB and each linear-chain
greedy walk takes < 0.25 ms in pure numpy.
"""

from __future__ import annotations

import json
import mmap
import os
import struct
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np


def _bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    return (arr_u16.astype(np.uint32) << 16).view(np.float32)


class MmapCandidateSelector:
    """Exact BF16 CandidateSelector greedy linear-chain walk (zero torch)."""

    def __init__(self, safetensors_path: str | Path) -> None:
        self.path = Path(safetensors_path)
        self._fd = os.open(str(self.path), os.O_RDONLY)
        try:
            st = os.fstat(self._fd)
            self._mm = mmap.mmap(self._fd, st.st_size, access=mmap.ACCESS_READ)
            hlen = struct.unpack_from("<Q", self._mm, 0)[0]
            hdr = json.loads(bytes(self._mm[8 : 8 + hlen]).decode("utf-8"))
            data_base = 8 + hlen

            def _view_u16(key: str) -> np.ndarray:
                info = hdr[key]
                if info.get("dtype") != "BF16":
                    raise ValueError(f"{key}: expected BF16, got {info.get('dtype')}")
                o0, o1 = info["data_offsets"]
                shape = tuple(int(x) for x in info["shape"])
                return np.frombuffer(
                    self._mm,
                    dtype=np.uint16,
                    count=(o1 - o0) // 2,
                    offset=data_base + o0,
                ).reshape(shape)

            hproj_u16 = _view_u16("candidate_selector.hidden_projection.weight")
            # Keep transposed [3072, 256] f32 (~3 MiB) for fast BLAS matmul.
            self._hproj_t = np.ascontiguousarray(
                _bf16_u16_to_f32(hproj_u16).T, dtype=np.float32
            )
            self._pred_u16 = _view_u16("candidate_selector.predecessor_codebook")
            self._succ_u16 = _view_u16("candidate_selector.successor_codebook")
            self.vocab_size = int(self._pred_u16.shape[0])
            self.rank = int(self._pred_u16.shape[1])
        except Exception:
            self.close()
            raise

    @classmethod
    def load_optional(
        cls, tlwu_bin_path: Optional[str | Path] = None
    ) -> Optional["MmapCandidateSelector"]:
        candidates: List[Path] = []
        if tlwu_bin_path:
            p = Path(tlwu_bin_path)
            candidates.append(p.parent / "model.safetensors")
        candidates.append(
            Path(__file__).resolve().parents[1]
            / "models"
            / "dflash2-tlwu"
            / "model.safetensors"
        )
        for c in candidates:
            if c.is_file():
                try:
                    return cls(c)
                except Exception:
                    return None
        return None

    def select_greedy(
        self,
        h_bf16: bytes | bytearray | memoryview | np.ndarray,
        candidate_ids: np.ndarray,
        unary_logits: np.ndarray,
        anchor_token_id: int,
    ) -> Tuple[List[int], List[float]]:
        """Exact linear-chain greedy walk over [S, top_k] candidates.

        h_bf16: [S, 3072] BF16 hidden states (rows 1..S of tlwu output).
        candidate_ids: [S, K] int32 candidate token IDs.
        unary_logits:  [S, K] float32 unary logits from Penumbra Q4 screen.
        anchor_token_id: current anchor token ID.
        """
        s_len = int(candidate_ids.shape[0])
        if isinstance(h_bf16, np.ndarray):
            h_u16 = h_bf16.view(np.uint16).reshape(s_len, 3072)
        else:
            h_u16 = np.frombuffer(h_bf16, dtype=np.uint16, count=s_len * 3072).reshape(
                s_len, 3072
            )
        h_f32 = _bf16_u16_to_f32(h_u16)  # [S, 3072]
        h_proj = h_f32 @ self._hproj_t  # [S, 256]

        chosen: List[int] = []
        probs: List[float] = []
        vmax = self.vocab_size - 1
        prev_tok = max(0, min(int(anchor_token_id), vmax))
        for step in range(s_len):
            cids = np.clip(candidate_ids[step], 0, vmax)
            pred_v = _bf16_u16_to_f32(self._pred_u16[prev_tok]) * h_proj[step]  # [256]
            succ_m = _bf16_u16_to_f32(self._succ_u16[cids])  # [K, 256]
            edge = succ_m @ pred_v  # [K]
            sc = unary_logits[step] + edge
            best_i = int(np.argmax(sc))
            # Softmax probability of chosen candidate (for DynK / telemetry)
            m_sc = float(sc[best_i])
            ex = np.exp(sc - m_sc)
            p_best = float(1.0 / np.sum(ex))
            prev_tok = int(cids[best_i])
            chosen.append(prev_tok)
            probs.append(p_best)
        return chosen, probs

    def close(self) -> None:
        mm = getattr(self, "_mm", None)
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass
            self._mm = None
        fd = getattr(self, "_fd", -1)
        if fd >= 0:
            try:
                os.close(fd)
            except Exception:
                pass
            self._fd = -1
