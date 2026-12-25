"""Bit-exact .nc16 v2 + v3 archive loader over C++ O_DIRECT io_uring.

Handles BOTH:
  - v3 (NC16_SLAB_FLAG_W2_RAW_KM): raw K-major column-contiguous MXFP4 w2 +
    u16 alive-rank table + per-class min_freq dense BF16 tANS.
  - v2 legacy (NC16_SLAB_FLAG_W2_ZSKIP): K-major wave64 tANS MXFP4 w2 + i32 col_off.

Memory discipline:
  - Dense BF16 tANS + raw 1D params packed into ONE contiguous unified pool
    (<= 5.5 GiB enforced).
  - tok_embeddings stays 0 GiB RAM (O_DIRECT 8 KiB row read per token).
  - vision_mm stays 0 GiB RAM (not loaded during text turns).
  - mtp_layers.0 is never present / never loaded (pure K=1).
"""

from __future__ import annotations

import ctypes
import dataclasses
import struct
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import MAX_DENSE_RAM_GIB, process_rss_gib
from .runtime_bridge import HalBuffer, LoomGpuHal, UringReader

NC16_MAGIC = b"NC16\x00\x00\x00\x01"
NC16_SLAB_MAGIC = 0x3253434E  # "NCS2"
NC16_PAGE_ALIGN = 4096
NC16_STREAM_ALIGN = 64
NC16_TABLE_LOG = 10
NC16_TABLE_SIZE = 1024
NC16_MAX_ALPHA = 256
NC16_N_MOE_LAYERS = 28

NC16_DTYPE_BF16 = 1
NC16_DTYPE_F32 = 2
NC16_DTYPE_U8 = 3

NC16_CODEC_RAW = 0
NC16_CODEC_BF16_TANS_W64 = 1
NC16_CODEC_BF16_W2_ZSKIP = 2

NC16_SLAB_FLAG_W1_SCATTER = 1
NC16_SLAB_FLAG_W2_ZSKIP = 2
NC16_SLAB_FLAG_W2_RAW_KM = 4
NC16_TBL_NONE = 0xFFFF


def align_up(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1)


class Nc16GlobalHeader(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_char * 8),
        ("version", ctypes.c_uint32),
        ("header_bytes", ctypes.c_uint32),
        ("model_sha256", ctypes.c_uint8 * 32),
        ("n_layers", ctypes.c_uint32),
        ("n_moe_layers", ctypes.c_uint32),
        ("n_experts", ctypes.c_uint32),
        ("expert_in_dim", ctypes.c_uint32),
        ("expert_hidden_dim", ctypes.c_uint32),
        ("table_log", ctypes.c_uint32),
        ("n_ways", ctypes.c_uint32),
        ("page_align", ctypes.c_uint32),
        ("tans_tables_offset", ctypes.c_uint64),
        ("tans_tables_bytes", ctypes.c_uint64),
        ("tans_tables_count", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("dense_toc_offset", ctypes.c_uint64),
        ("dense_data_offset", ctypes.c_uint64),
        ("dense_data_bytes", ctypes.c_uint64),
        ("dense_toc_count", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("expert_toc_offset", ctypes.c_uint64),
        ("expert_data_offset", ctypes.c_uint64),
        ("expert_data_bytes", ctypes.c_uint64),
        ("expert_toc_count", ctypes.c_uint32),
        ("reserved1", ctypes.c_uint32),
        ("embed_offset", ctypes.c_uint64),
        ("embed_bytes", ctypes.c_uint64),
        ("embed_rows", ctypes.c_uint32),
        ("embed_cols", ctypes.c_uint32),
        ("embed_row_stride", ctypes.c_uint32),
        ("reserved2", ctypes.c_uint32),
        ("vision_toc_offset", ctypes.c_uint64),
        ("vision_data_offset", ctypes.c_uint64),
        ("vision_data_bytes", ctypes.c_uint64),
        ("vision_toc_count", ctypes.c_uint32),
        ("reserved3", ctypes.c_uint32),
        ("total_file_bytes", ctypes.c_uint64),
        ("header_crc32", ctypes.c_uint32),
        ("reserved4", ctypes.c_uint32),
        ("moe_layer_map", ctypes.c_uint16 * NC16_N_MOE_LAYERS),
        ("pad", ctypes.c_uint8 * (4096 - 304)),
    ]


class Nc16TansTableHdr(ctypes.Structure):
    _fields_ = [
        ("table_id", ctypes.c_uint32),
        ("table_log", ctypes.c_uint16),
        ("alphabet_size", ctypes.c_uint16),
        ("n_ways", ctypes.c_uint16),
        ("flags", ctypes.c_uint16),
        ("dtable_bytes", ctypes.c_uint32),
        ("norm_freq", ctypes.c_int16 * NC16_MAX_ALPHA),
        ("crc32", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 3),
    ]


class Nc16ExpertDesc(ctypes.Structure):
    _fields_ = [
        ("file_offset", ctypes.c_uint64),
        ("slab_bytes", ctypes.c_uint32),
        ("payload_bytes", ctypes.c_uint32),
        ("layer_idx", ctypes.c_uint16),
        ("moe_idx", ctypes.c_uint16),
        ("expert_idx", ctypes.c_uint16),
        ("n_alive", ctypes.c_uint16),
        ("tbl_w1_nib", ctypes.c_uint16),
        ("tbl_w2_nib", ctypes.c_uint16),
        ("w1_base_e8m0", ctypes.c_uint16),
        ("flags", ctypes.c_uint16),
        ("w1_stream_bytes", ctypes.c_uint32),
        ("w2_stream_bytes", ctypes.c_uint32),
        ("neg0_canon_count", ctypes.c_uint32),
        ("crc32", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 4),
    ]


class Nc16ExpertSlabHdr(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("layer_idx", ctypes.c_uint16),
        ("moe_idx", ctypes.c_uint16),
        ("expert_idx", ctypes.c_uint16),
        ("n_alive", ctypes.c_uint16),
        ("tbl_w1_nib", ctypes.c_uint16),
        ("tbl_w2_nib", ctypes.c_uint16),
        ("w1_base_e8m0", ctypes.c_uint16),
        ("flags", ctypes.c_uint16),
        ("w1_meta_off", ctypes.c_uint32),
        ("w1_meta_len", ctypes.c_uint32),
        ("w1_stream_off", ctypes.c_uint32),
        ("w1_stream_len", ctypes.c_uint32),
        ("w2_scales_off", ctypes.c_uint32),
        ("w2_scales_len", ctypes.c_uint32),
        ("w2_col_off_off", ctypes.c_uint32),
        ("w2_col_off_len", ctypes.c_uint32),
        ("w2_stream_off", ctypes.c_uint32),
        ("w2_stream_len", ctypes.c_uint32),
        ("neg0_canon_count", ctypes.c_uint32),
        ("payload_bytes", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 15),
        ("alive_bitmap", ctypes.c_uint64 * 64),
    ]


class Nc16TensorDesc(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char * 64),
        ("file_offset", ctypes.c_uint64),
        ("raw_bytes", ctypes.c_uint64),
        ("stream0_bytes", ctypes.c_uint32),
        ("stream1_bytes", ctypes.c_uint32),
        ("shape", ctypes.c_uint32 * 4),
        ("ndim", ctypes.c_uint8),
        ("dtype", ctypes.c_uint8),
        ("codec", ctypes.c_uint8),
        ("reserved0", ctypes.c_uint8),
        ("table_id", ctypes.c_uint16),
        ("flags", ctypes.c_uint16),
        ("crc32", ctypes.c_uint32),
        ("stream1_off", ctypes.c_uint32),
        ("stream2_bytes", ctypes.c_uint32),
    ]


assert ctypes.sizeof(Nc16GlobalHeader) == 4096
assert ctypes.sizeof(Nc16ExpertDesc) == 64
assert ctypes.sizeof(Nc16ExpertSlabHdr) == 640
assert ctypes.sizeof(Nc16TensorDesc) == 128


def tensor_stream2_off(td: Nc16TensorDesc) -> int:
    return align_up(int(td.stream1_off) + int(td.stream1_bytes), NC16_STREAM_ALIGN)


def tensor_total_packed_bytes(td: Nc16TensorDesc) -> int:
    if td.codec == NC16_CODEC_RAW:
        return int(td.stream0_bytes)
    return tensor_stream2_off(td) + int(td.stream2_bytes)


@dataclasses.dataclass
class DenseTensorView:
    """View of one dense tensor inside the contiguous dense pool."""

    name: str
    shape: Tuple[int, ...]
    dtype: int
    codec: int
    table_id: int
    pool_offset: int
    total_bytes: int
    stream0_off: int
    stream0_bytes: int
    stream1_off: int
    stream1_bytes: int
    stream2_off: int
    stream2_bytes: int


@dataclasses.dataclass
class AbliterationHookData:
    """Optional <= 400 KB gated abliteration directions (disabled by default)."""

    layer_dirs_bf16: Dict[int, np.ndarray]  # block_idx -> [3, rank, 3072] uint16 BF16
    alpha: float = 1.0
    tau: float = 0.0
    norm_preserve: bool = True
    total_bytes: int = 0


def load_abliteration_file(path: str | Path) -> AbliterationHookData:
    """Loads optional <= 400 KB gated abliteration hook from .npz file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"abliteration file not found: {p}")
    z = np.load(p)
    dirs: Dict[int, np.ndarray] = {}
    total_b = 0
    for k in z.files:
        if k.startswith("layer_"):
            bidx = int(k.split("_", 1)[1])
            arr = np.ascontiguousarray(z[k], dtype=np.uint16)
            assert arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] == 3072
            dirs[bidx] = arr
            total_b += arr.nbytes
    if total_b > 512 * 1024:
        raise ValueError(f"abliteration hook too large: {total_b} B (> 512 KiB)")
    alpha = float(z["alpha"]) if "alpha" in z.files else 1.0
    tau = float(z["tau"]) if "tau" in z.files else 0.0
    norm_preserve = bool(int(z["norm_preserve"])) if "norm_preserve" in z.files else True
    return AbliterationHookData(
        layer_dirs_bf16=dirs,
        alpha=alpha,
        tau=tau,
        norm_preserve=norm_preserve,
        total_bytes=total_b,
    )


class Nc16Archive:
    """Opened .nc16 v2/v3 archive backed by C++ O_DIRECT io_uring."""

    def __init__(self, path: str | Path, use_o_direct: bool = True, queue_depth: int = 16):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f".nc16 archive not found: {self.path}")
        self.uring = UringReader(self.path, use_o_direct=use_o_direct, queue_depth=queue_depth)

        hdr_bytes = self.uring.read_bytes(0, 4096)
        self.hdr = Nc16GlobalHeader.from_buffer_copy(hdr_bytes)
        if hdr_bytes[:8] != NC16_MAGIC:
            raise ValueError(f"bad .nc16 magic: {hdr_bytes[:8]!r}")
        if int(self.hdr.version) not in (2, 3):
            raise ValueError(f"unsupported .nc16 version: {self.hdr.version} (expected 2 or 3)")
        if int(self.hdr.table_log) != NC16_TABLE_LOG:
            raise ValueError(f"unsupported table_log={self.hdr.table_log} (expected 10)")

        self.version = int(self.hdr.version)
        self.luts: Dict[int, np.ndarray] = {}
        self.dense_toc: Dict[str, Nc16TensorDesc] = {}
        self.expert_toc: List[Nc16ExpertDesc] = []
        self.expert_map: Dict[Tuple[int, int], int] = {}  # (moe_idx, expert_idx) -> item_id

        self._load_tables_and_tocs()

    def close(self) -> None:
        if getattr(self, "uring", None) is not None:
            self.uring.close()
            self.uring = None

    def __del__(self) -> None:
        self.close()

    def _load_tables_and_tocs(self) -> None:
        # 1. Shared 4 KiB tANS LUTs
        if self.hdr.tans_tables_count > 0 and self.hdr.tans_tables_bytes > 0:
            tbl_blob = self.uring.read_bytes(
                int(self.hdr.tans_tables_offset), int(self.hdr.tans_tables_bytes)
            )
            pos = 0
            th_sz = ctypes.sizeof(Nc16TansTableHdr)
            for _ in range(int(self.hdr.tans_tables_count)):
                th = Nc16TansTableHdr.from_buffer_copy(tbl_blob[pos : pos + th_sz])
                lut = np.frombuffer(
                    tbl_blob[pos + th_sz : pos + th_sz + int(th.dtable_bytes)], dtype=np.int32
                ).copy()
                self.luts[int(th.table_id)] = lut
                pos += align_up(th_sz + int(th.dtable_bytes), NC16_STREAM_ALIGN)

        # 2. Dense TOC
        if self.hdr.dense_toc_count > 0:
            dense_b = self.uring.read_bytes(
                int(self.hdr.dense_toc_offset), int(self.hdr.dense_toc_count) * 128
            )
            for i in range(int(self.hdr.dense_toc_count)):
                td = Nc16TensorDesc.from_buffer_copy(dense_b[i * 128 : (i + 1) * 128])
                name = td.name.decode("utf-8")
                self.dense_toc[name] = td

        # 3. Expert TOC
        if self.hdr.expert_toc_count > 0:
            exp_b = self.uring.read_bytes(
                int(self.hdr.expert_toc_offset), int(self.hdr.expert_toc_count) * 64
            )
            for i in range(int(self.hdr.expert_toc_count)):
                ed = Nc16ExpertDesc.from_buffer_copy(exp_b[i * 64 : (i + 1) * 64])
                self.expert_toc.append(ed)
                self.expert_map[(int(ed.moe_idx), int(ed.expert_idx))] = i

    @property
    def uses_raw_w2(self) -> bool:
        if not self.expert_toc:
            return self.version >= 3
        return bool(int(self.expert_toc[0].flags) & NC16_SLAB_FLAG_W2_RAW_KM)

    @property
    def dense_data_bytes(self) -> int:
        return int(self.hdr.dense_data_bytes)

    def read_embedding_row_f32(self, token_id: int) -> np.ndarray:
        """Zero-RAM O_DIRECT lookup of one tok_embeddings row [3072] -> float32."""
        if token_id < 0 or token_id >= int(self.hdr.embed_rows):
            raise IndexError(f"token_id {token_id} out of range [0, {self.hdr.embed_rows})")
        row_bytes = int(self.hdr.embed_cols) * 2
        raw = self.uring.read_embed_row(
            int(self.hdr.embed_offset),
            int(token_id),
            int(self.hdr.embed_row_stride),
            row_bytes,
        )
        u16 = raw.view(np.uint16)
        u32 = u16.astype(np.uint32) << 16
        return u32.view(np.float32).copy()

    def load_dense_into_hal(
        self, hal: LoomGpuHal, max_dense_gib: float = MAX_DENSE_RAM_GIB
    ) -> Tuple[HalBuffer, Dict[str, DenseTensorView], Dict[int, Tuple[HalBuffer, int]]]:
        """Streams the entire dense section from .nc16 straight into ONE unified HAL buffer
        via O_DIRECT io_uring (<= 5.5 GiB enforced, zero duplicate CPU copy!)."""
        dense_bytes = int(self.hdr.dense_data_bytes)
        if dense_bytes / (1024.0**3) > max_dense_gib:
            raise MemoryError(
                f"dense section {dense_bytes / (1024.0**3):.3f} GiB exceeds {max_dense_gib:.2f} GiB cap"
            )

        # Pack LUTs at the tail of the dense buffer so everything lives in ONE allocation.
        lut_ids = sorted(self.luts.keys())
        luts_base = align_up(dense_bytes, NC16_PAGE_ALIGN)
        total_alloc = align_up(luts_base + len(lut_ids) * 4096, NC16_PAGE_ALIGN)
        if total_alloc / (1024.0**3) > max_dense_gib:
            raise MemoryError(
                f"dense+LUTs {total_alloc / (1024.0**3):.3f} GiB exceeds {max_dense_gib:.2f} GiB cap"
            )

        dense_buf = hal.alloc_buffer(total_alloc, min_alignment=NC16_PAGE_ALIGN)

        # Stream dense_data in 16 MiB chunks via O_DIRECT io_uring (aligned bounce -> HAL buffer)
        chunk_sz = 16 * 1024 * 1024
        src_base = int(self.hdr.dense_data_offset)
        done = 0
        while done < dense_bytes:
            n = min(chunk_sz, dense_bytes - done)
            self.uring.read_into_ptr(
                src_base + done, n, dense_buf.host_ptr + done, direct=False
            )
            done += n

        # Copy 4 KiB LUTs at luts_base
        lut_views: Dict[int, Tuple[HalBuffer, int]] = {}
        for idx, tid in enumerate(lut_ids):
            off = luts_base + idx * 4096
            dense_buf.i32(off, 1024)[:] = self.luts[tid]
            lut_views[tid] = (dense_buf, off)

        # Build exact relative views for every dense tensor
        views: Dict[str, DenseTensorView] = {}
        for name, td in self.dense_toc.items():
            rel_off = int(td.file_offset) - src_base
            assert rel_off >= 0, f"dense tensor {name} offset before dense_data_offset"
            s2_off = tensor_stream2_off(td) if td.codec != NC16_CODEC_RAW else 0
            tot = tensor_total_packed_bytes(td)
            views[name] = DenseTensorView(
                name=name,
                shape=tuple(int(td.shape[i]) for i in range(int(td.ndim))),
                dtype=int(td.dtype),
                codec=int(td.codec),
                table_id=int(td.table_id),
                pool_offset=rel_off,
                total_bytes=tot,
                stream0_off=rel_off,
                stream0_bytes=int(td.stream0_bytes),
                stream1_off=rel_off + int(td.stream1_off),
                stream1_bytes=int(td.stream1_bytes),
                stream2_off=rel_off + s2_off,
                stream2_bytes=int(td.stream2_bytes),
            )

        return dense_buf, views, lut_views

    def read_slab_header_from_ptr(self, base_u8: np.ndarray) -> Nc16ExpertSlabHdr:
        sh = Nc16ExpertSlabHdr.from_buffer_copy(bytes(base_u8[:640]))
        if int(sh.magic) != NC16_SLAB_MAGIC:
            raise ValueError(f"corrupt expert slab magic: 0x{sh.magic:08x}")
        return sh

    def summary(self) -> dict:
        return {
            "path": str(self.path),
            "version": self.version,
            "w2_format": "raw_km_v3" if self.uses_raw_w2 else "tans_zskip_v2",
            "tans_tables": len(self.luts),
            "dense_tensors": len(self.dense_toc),
            "dense_data_gib": round(self.dense_data_bytes / (1024.0**3), 3),
            "expert_slabs": len(self.expert_toc),
            "embed_rows": int(self.hdr.embed_rows),
            "embed_cols": int(self.hdr.embed_cols),
            "embed_ram_gib": 0.0,
            "vision_tensors": int(self.hdr.vision_toc_count),
            "rss_gib": round(process_rss_gib(), 3),
        }
