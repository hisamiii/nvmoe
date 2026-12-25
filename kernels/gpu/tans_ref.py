"""Reference tANS (table_log=10, 4 KiB LUT) encoder/decoder and bit-exact
reference implementations for NemoChonk-16G Day 1 T1.3 GPU kernels.

Matches:
  - kernels/gpu/nc16_tans_bf16.loom
  - kernels/gpu/nc16_tans_mxfp4.loom
  - kernels/gpu/nc16_abliterate.loom
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

TABLE_LOG = 10
TABLE_SIZE = 1 << TABLE_LOG  # 1024 entries * 4B = 4096 B (exact 4 KiB LDS LUT)
SPREAD_STEP = (TABLE_SIZE >> 1) + (TABLE_SIZE >> 3) + 3  # 643, coprime to 1024

KVALUES_MXFP4 = np.array(
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12],
    dtype=np.float32,
)
KVALUES_MXFP4_I32 = KVALUES_MXFP4.astype(np.int32)


def normalize_frequencies(
    counts: np.ndarray, table_size: int = TABLE_SIZE, min_freq: int = 4
) -> np.ndarray:
    """Normalize symbol counts to sum to table_size with >= min_freq for every active symbol.
    min_freq=4 with table_size=1024 guarantees nb_bits <= 8 so 4 symbols consume <= 32 bits
    (1 amortized u32 refill per 4 weights).
    """
    counts = np.asarray(counts, dtype=np.int64)
    active = np.nonzero(counts > 0)[0]
    if len(active) == 0:
        raise ValueError("counts must have at least one active symbol")
    if len(active) * min_freq > table_size:
        min_freq = 1
    if len(active) > table_size:
        raise ValueError(f"too many active symbols ({len(active)} > {table_size})")

    total = int(counts[active].sum())
    scaled = np.maximum(min_freq, np.round(counts[active] * (table_size / total)).astype(np.int64))
    diff = int(table_size - scaled.sum())

    if diff > 0:
        # Add to most frequent symbols
        order = np.argsort(-counts[active])
        for i in range(diff):
            scaled[order[i % len(order)]] += 1
    elif diff < 0:
        # Subtract from symbols with scaled > min_freq
        order = np.argsort(-scaled)
        rem = -diff
        idx = 0
        while rem > 0:
            pos = order[idx % len(order)]
            if scaled[pos] > min_freq:
                scaled[pos] -= 1
                rem -= 1
            idx += 1

    freqs = np.zeros_like(counts, dtype=np.int64)
    freqs[active] = scaled
    assert int(freqs.sum()) == table_size
    return freqs


class TansTable:
    """Unified 4 KiB tANS table (table_log=10, 1024 x u32)."""

    def __init__(self, freqs: np.ndarray):
        freqs = np.asarray(freqs, dtype=np.int64)
        assert int(freqs.sum()) == TABLE_SIZE
        self.freqs = freqs

        # Spread symbols deterministically across [0, TABLE_SIZE - 1]
        sym_at = np.empty(TABLE_SIZE, dtype=np.int32)
        pos = 0
        for s, f in enumerate(freqs):
            for _ in range(int(f)):
                sym_at[pos] = s
                pos = (pos + SPREAD_STEP) & (TABLE_SIZE - 1)
        self.sym_at = sym_at

        # Build decode LUT (1024 x u32) and inverse encode lookup (s, y) -> state
        # Bit layout (table_log=10, min_freq>=4 -> nb_bits <= 8 -> mask fits in 8 bits!):
        #   bits [ 9: 0] = new_state_base (0..1023)
        #   bits [13:10] = nb_bits (0..8)
        #   bits [21:14] = mask = (1 << nb_bits) - 1 (0..255)
        # MXFP4 format: bits [31:24] = signed int8 kvalues_mxfp4[s] (-12..+12)
        # BF16  format: bits [30:23] = 8-bit BF16 exponent (pre-shifted to FP32 exp position!)
        lut = np.empty(TABLE_SIZE, dtype=np.uint32)
        lut_bf16 = np.empty(TABLE_SIZE, dtype=np.uint32)
        occ = freqs.copy()
        enc_state: dict[tuple[int, int], int] = {}
        for x in range(TABLE_SIZE):
            s = int(sym_at[x])
            y = int(occ[s])
            occ[s] += 1
            nb_bits = TABLE_LOG - (y.bit_length() - 1)
            new_state_base = (y << nb_bits) - TABLE_SIZE
            assert 0 <= s <= 255
            assert 0 <= nb_bits <= 8, f"nb_bits={nb_bits} > 8 (requires min_freq>=4)"
            assert 0 <= new_state_base < TABLE_SIZE
            mask = (1 << nb_bits) - 1
            kval_u8 = (int(KVALUES_MXFP4[s]) & 0xFF) if s < 16 else s
            lut[x] = np.uint32((kval_u8 << 24) | (mask << 14) | (nb_bits << 10) | new_state_base)
            lut_bf16[x] = np.uint32((s << 23) | (mask << 14) | (nb_bits << 10) | new_state_base)
            enc_state[(s, y)] = x

        self.lut = lut
        self.lut_bf16 = lut_bf16
        self.enc_state = enc_state

    @classmethod
    def from_symbols(cls, symbols: np.ndarray, alphabet_size: int = 256) -> "TansTable":
        counts = np.bincount(np.asarray(symbols, dtype=np.int64).ravel(), minlength=alphabet_size)
        return cls(normalize_frequencies(counts))

    def encode_row_ops(self, symbols: Sequence[int]) -> tuple[int, list[tuple[int, int]]]:
        """Encode a sequence of symbols into (init_state, forward_bit_ops).
        Each op in forward_bit_ops is (bits_value, nb_bits) in decoder read order.
        """
        state = 0
        rev_ops: list[tuple[int, int]] = []
        freqs = self.freqs
        enc_state = self.enc_state
        for s in reversed(symbols):
            s_int = int(s)
            f = int(freqs[s_int])
            x_full = state + TABLE_SIZE
            # Choose nb such that y = x_full >> nb is in [f, 2*f - 1]
            nb = TABLE_LOG - (f.bit_length() - 1)
            y = x_full >> nb
            if y >= 2 * f:
                nb += 1
                y = x_full >> nb
            elif y < f:
                nb -= 1
                y = x_full >> nb
            bits = x_full & ((1 << nb) - 1)
            state = enc_state[(s_int, y)]
            rev_ops.append((bits, nb))
        rev_ops.reverse()
        return state, rev_ops


def pack_bit_ops_u16(ops: Sequence[tuple[int, int]]) -> np.ndarray:
    """Pack a sequence of (val, nbits) LSB-first into little-endian uint16 words."""
    words: list[int] = []
    bitbuf = 0
    bits_avail = 0
    for val, nb in ops:
        if nb == 0:
            continue
        bitbuf |= (val & ((1 << nb) - 1)) << bits_avail
        bits_avail += nb
        while bits_avail >= 16:
            words.append(bitbuf & 0xFFFF)
            bitbuf >>= 16
            bits_avail -= 16
    if bits_avail > 0:
        words.append(bitbuf & 0xFFFF)
    return np.array(words, dtype=np.uint16)


def e8m0_to_fp32_half(e: int) -> float:
    """Bit-exact GGML_E8M0_TO_FP32_HALF(e)."""
    e = int(e) & 0xFF
    if e < 2:
        bits = np.uint32(0x00200000 << e)
    else:
        bits = np.uint32((e - 1) << 23)
    return float(bits.view(np.float32))


def e8m0_prefix_ops(e: int, base_e8m0: int) -> list[tuple[int, int]]:
    """Bit-exact 1-bit+escape E8M0 prefix code:
      0          -> base_e8m0
      10         -> base_e8m0 + 1
      11xxxxxxxx -> raw 8-bit E8M0
    """
    e = int(e) & 0xFF
    if e == base_e8m0:
        return [(0, 1)]
    if e == ((base_e8m0 + 1) & 0xFF):
        return [(1, 1), (0, 1)]
    return [(1, 1), (1, 1), (e, 8)]


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even FP32 -> BF16 uint16."""
    u32 = np.asarray(arr, dtype=np.float32).view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + rounding) >> np.uint32(16)).astype(np.uint16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Exact BF16 uint16 -> FP32."""
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def _interleave_wave64_u16(row_words: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Pack per-row u16 streams into wave64-interleaved 128-byte coalesced tiles.

    For each group of 64 rows: layout is [max_len + 2, 64] uint16 so lane l reads
    at (grp_base + l) with stride +64 (100% coalesced 128-byte cache-line loads).
    Returns (row_offsets_i32[N], stream_u16).
    """
    n = len(row_words)
    n_grp = (n + 63) // 64
    row_offsets = np.empty(n, dtype=np.int32)
    chunks: list[np.ndarray] = []
    cur_base = 0
    for g in range(n_grp):
        r0 = g * 64
        r1 = min(r0 + 64, n)
        max_len = max((len(row_words[r]) for r in range(r0, r1)), default=0)
        tile = np.zeros((max_len + 2, 64), dtype=np.uint16)  # +2 sentinel rows
        for l, r in enumerate(range(r0, r1)):
            w = row_words[r]
            tile[: len(w), l] = w
            row_offsets[r] = cur_base + l
        chunks.append(tile.reshape(-1))
        cur_base += tile.size
    return row_offsets, np.concatenate(chunks)


def pack_bit_ops_u32(ops: Sequence[tuple[int, int]]) -> np.ndarray:
    """Pack a sequence of (val, nbits) LSB-first into little-endian uint32 words."""
    words: list[int] = []
    bitbuf = 0
    bits_avail = 0
    for val, nb in ops:
        if nb == 0:
            continue
        bitbuf |= (val & ((1 << nb) - 1)) << bits_avail
        bits_avail += nb
        while bits_avail >= 32:
            words.append(bitbuf & 0xFFFFFFFF)
            bitbuf >>= 32
            bits_avail -= 32
    if bits_avail > 0:
        words.append(bitbuf & 0xFFFFFFFF)
    return np.array(words, dtype=np.uint32)


def _interleave_wave64_u32(row_words: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Pack per-row u32 streams into wave64-interleaved 256-byte coalesced tiles."""
    n = len(row_words)
    n_grp = (n + 63) // 64
    row_offsets = np.empty(n, dtype=np.int32)
    chunks: list[np.ndarray] = []
    cur_base = 0
    for g in range(n_grp):
        r0 = g * 64
        r1 = min(r0 + 64, n)
        max_len = max((len(row_words[r]) for r in range(r0, r1)), default=0)
        tile = np.zeros((max_len + 2, 64), dtype=np.uint32)  # +2 sentinel rows
        for l, r in enumerate(range(r0, r1)):
            w = row_words[r]
            tile[: len(w), l] = w
            row_offsets[r] = cur_base + l
        chunks.append(tile.reshape(-1))
        cur_base += tile.size
    return row_offsets, np.concatenate(chunks)


def pack_tans_bf16_matrix(
    w_bf16_u16: np.ndarray,
    table: TansTable | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, TansTable]:
    """Pack BF16 weight matrix [N, K] (K multiple of 16) for nc16_tans_bf16.loom.

    Returns:
      lut_i32:    [1024] int32 (4 KiB LDS LUT)
      row_meta:   [N, 3] int32 = [(st1<<16)|st0, (st3<<16)|st2, wave64_interleaved_u32_offset]
      stream_i32: [stream_len] int32 (wave64-interleaved u32 words, stride 64)
      sign_mant:  [ceil(N/64), K/16, 64, 16] int8 (wave64 128-bit coalesced)
      table:      TansTable
    """
    n, k = w_bf16_u16.shape
    assert k % 16 == 0
    exps = ((w_bf16_u16 >> np.uint16(7)) & np.uint16(0xFF)).astype(np.uint8)
    sign = ((w_bf16_u16 >> np.uint16(15)) & np.uint16(1)).astype(np.uint8)
    mant = (w_bf16_u16 & np.uint16(0x7F)).astype(np.uint8)
    sm = ((sign << np.uint8(7)) | mant).astype(np.uint8)

    if table is None:
        table = TansTable.from_symbols(exps, alphabet_size=256)

    p01 = np.empty(n, dtype=np.int32)
    p23 = np.empty(n, dtype=np.int32)
    row_words: list[np.ndarray] = []
    for r in range(n):
        row_e = exps[r]
        st0, ops0 = table.encode_row_ops(row_e[0::4])
        st1, ops1 = table.encode_row_ops(row_e[1::4])
        st2, ops2 = table.encode_row_ops(row_e[2::4])
        st3, ops3 = table.encode_row_ops(row_e[3::4])
        p01[r] = (st1 << 16) | st0
        p23[r] = (st3 << 16) | st2
        # Interleave bit ops in exact decoder consumption order: (0, 1, 2, 3) per k4 step
        interleaved: list[tuple[int, int]] = []
        for j in range(k // 4):
            interleaved.append(ops0[j])
            interleaved.append(ops1[j])
            interleaved.append(ops2[j])
            interleaved.append(ops3[j])
        row_words.append(pack_bit_ops_u32(interleaved))

    row_offsets, stream_u32 = _interleave_wave64_u32(row_words)
    row_meta = np.stack([p01, p23, row_offsets], axis=-1).astype(np.int32)

    # Wave64 128-bit coalesced sign+mantissa layout: [ceil(N/64), K/16, 64, 16] i8 (= [..., 64, 4] i32)
    n_grp = (n + 63) // 64
    sm_pad = np.zeros((n_grp * 64, k), dtype=np.uint8)
    sm_pad[:n, :] = sm
    sm_coalesced = sm_pad.reshape(n_grp, 64, k // 16, 16).transpose(0, 2, 1, 3).copy()

    return (
        table.lut_bf16.view(np.int32),
        row_meta,
        stream_u32.view(np.int32),
        sm_coalesced.view(np.int8),
        table,
    )


def pack_tans_bf16_ksplit(
    w_bf16_u16: np.ndarray,
    k_split: int = 4,
    table: TansTable | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, TansTable]:
    """Pack BF16 matrix [N, K] with K-split independent tANS checkpoints.

    Returns:
      lut_i32:    [1024] int32
      meta_ks:    [k_split, N, 3] int32
      stream_i32: [stream_len] int32
      sm_i8:      [ceil(N/64), K/16, 64, 16] int8 (identical to non-split!)
      table:      TansTable
    """
    n, k = w_bf16_u16.shape
    assert k % 16 == 0
    exps = ((w_bf16_u16 >> np.uint16(7)) & np.uint16(0xFF)).astype(np.uint8)
    sign = ((w_bf16_u16 >> np.uint16(15)) & np.uint16(1)).astype(np.uint8)
    mant = (w_bf16_u16 & np.uint16(0x7F)).astype(np.uint8)
    sm = ((sign << np.uint8(7)) | mant).astype(np.uint8)
    if table is None:
        table = TansTable.from_symbols(exps, alphabet_size=256)

    k16 = k // 16
    j_chunk = (k16 + k_split - 1) // k_split
    meta_parts: list[np.ndarray] = []
    stream_parts: list[np.ndarray] = []
    cur_off = 0
    for ks in range(k_split):
        j0 = ks * j_chunk
        j1 = min(j0 + j_chunk, k16)
        if j0 < j1:
            _, m_ks, s_ks, _, _ = pack_tans_bf16_matrix(
                w_bf16_u16[:, j0 * 16 : j1 * 16], table=table
            )
            m_ks[:, 2] += cur_off
            meta_parts.append(m_ks)
            stream_parts.append(s_ks)
            cur_off += len(s_ks)
        else:
            meta_parts.append(np.zeros((n, 3), dtype=np.int32))

    meta_ks = np.stack(meta_parts, axis=0).astype(np.int32)
    stream_all = (
        np.concatenate(stream_parts, axis=0).astype(np.int32)
        if stream_parts
        else np.zeros(65, dtype=np.int32)
    )
    n_grp = (n + 63) // 64
    sm_pad = np.zeros((n_grp * 64, k), dtype=np.uint8)
    sm_pad[:n, :] = sm
    sm_coalesced = sm_pad.reshape(n_grp, 64, k16, 16).transpose(0, 2, 1, 3).copy()
    return table.lut_bf16.view(np.int32), meta_ks, stream_all, sm_coalesced.view(np.int8), table


def pack_tans_mxfp4_rows(
    nibbles: np.ndarray,
    scales_e8m0: np.ndarray,
    base_e8m0: int = 120,
    table: TansTable | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, TansTable]:
    """Pack MXFP4 rows [N, n_blocks, 32] nibbles + [N, n_blocks] E8M0 scales.

    Interleaves 1-bit+escape E8M0 scale bits before each 32-nibble block's tANS bits
    inside the same u16 lane bitstream.
    """
    n, n_blocks, blk_sz = nibbles.shape
    assert blk_sz == 32
    assert scales_e8m0.shape == (n, n_blocks)

    if table is None:
        table = TansTable.from_symbols(nibbles, alphabet_size=16)

    p01 = np.empty(n, dtype=np.int32)
    p23 = np.empty(n, dtype=np.int32)
    row_words: list[np.ndarray] = []

    for r in range(n):
        flat_nibs = nibbles[r].reshape(-1)
        st0, ops0 = table.encode_row_ops(flat_nibs[0::4])
        st1, ops1 = table.encode_row_ops(flat_nibs[1::4])
        st2, ops2 = table.encode_row_ops(flat_nibs[2::4])
        st3, ops3 = table.encode_row_ops(flat_nibs[3::4])
        p01[r] = (st1 << 16) | st0
        p23[r] = (st3 << 16) | st2
        # Interleave E8M0 prefix code before each block's 8 quads of 4-way tANS ops
        combined_ops: list[tuple[int, int]] = []
        for b in range(n_blocks):
            combined_ops.extend(e8m0_prefix_ops(int(scales_e8m0[r, b]), base_e8m0))
            for q in range(8):
                qi = b * 8 + q
                combined_ops.append(ops0[qi])
                combined_ops.append(ops1[qi])
                combined_ops.append(ops2[qi])
                combined_ops.append(ops3[qi])
        row_words.append(pack_bit_ops_u32(combined_ops))

    row_offsets, stream_u32 = _interleave_wave64_u32(row_words)
    row_meta = np.stack([p01, p23, row_offsets], axis=-1).astype(np.int32)
    return table.lut.view(np.int32), row_meta, stream_u32.view(np.int32), table


def pack_tans_mxfp4_w2_ksplit(
    nibbles: np.ndarray,
    scales_e8m0: np.ndarray,
    base_e8m0: int = 120,
    table: TansTable | None = None,
    k_split: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, TansTable]:
    """Pack MXFP4 w2 matrix [N, n_blocks, 32] with K-split checkpoints for nc16_tans_mxfp4_w2_slot."""
    n, n_blocks, _ = nibbles.shape
    if table is None:
        table = TansTable.from_symbols(nibbles, alphabet_size=16)

    bps = (n_blocks + k_split - 1) // k_split
    meta_parts: list[np.ndarray] = []
    stream_parts: list[np.ndarray] = []
    cur_off = 0
    for ks in range(k_split):
        b0 = ks * bps
        b1 = min(b0 + bps, n_blocks)
        if b0 < b1:
            _, m_ks, s_ks, _ = pack_tans_mxfp4_rows(
                nibbles[:, b0:b1, :], scales_e8m0[:, b0:b1], base_e8m0=base_e8m0, table=table
            )
            m_ks[:, 2] += cur_off
            meta_parts.append(m_ks)
            stream_parts.append(s_ks)
            cur_off += len(s_ks)
        else:
            meta_parts.append(np.zeros((n, 3), dtype=np.int32))
    w2_meta = np.concatenate(meta_parts, axis=0)
    w2_stream = np.concatenate(stream_parts, axis=0) if stream_parts else np.zeros(4, dtype=np.int32)
    return table.lut.view(np.int32), w2_meta, w2_stream, table


def _pack_kmajor_col_wave64_u32(col_syms_12x64: np.ndarray, table: TansTable) -> np.ndarray:
    """Pack a single K-column [12, 64] symbols into wave64-interleaved u32 tile [max_len+2, 64].
    2-way interleaved tANS states (even/odd rows):
      word 0 bits [9:0]   = init_st0 (rows 0,2,4,6,8,10)
      word 0 bits [19:10] = init_st1 (rows 1,3,5,7,9,11)
      word 0 bits [31:20] = first 12 bits of interleaved (ops0[p], ops1[p]) for p=0..5
    +2 sentinel rows guarantee branchless Word 1/2/3 loads are always in-bounds.
    """
    lane_words: list[np.ndarray] = []
    for l in range(64):
        col = col_syms_12x64[:, l]
        st0, ops0 = table.encode_row_ops(col[0::2])
        st1, ops1 = table.encode_row_ops(col[1::2])
        interleaved: list[tuple[int, int]] = [(st0, 10), (st1, 10)]
        for p in range(6):
            interleaved.append(ops0[p])
            interleaved.append(ops1[p])
        lane_words.append(pack_bit_ops_u32(interleaved))
    max_len = max((len(w) for w in lane_words), default=1)
    tile = np.zeros((max(max_len, 2), 64), dtype=np.uint32)
    for l, w in enumerate(lane_words):
        tile[: len(w), l] = w
    return tile.reshape(-1)


def pack_mxfp4_w2_raw_km(
    nibbles: np.ndarray,
    scales_e8m0: np.ndarray,
    alive_bitmap: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Raw K-major column-contiguous MXFP4 w2 (v3 NC16_SLAB_FLAG_W2_RAW_KM).

    Bit-identical to packer/tans_codec.c:nc16_pack_mxfp4_w2_raw_km.
      nibbles:      [768, n_cols] original order, or [768, n_alive] compacted
                    alive order when alive_bitmap is given.
      scales_e8m0:  [768, n_blocks] E8M0 scales (original block layout).
      alive_bitmap: [64] u64, bit j = 1 iff original column j is alive.
    Returns:
      scales_km: [n_blocks, 12, 64] int8 (K-major raw E8M0 scales)
      col_rank:  [n_cols] uint16 alive-rank per original column (0 for dead)
      raw:       [n_alive * 384] uint8; alive column c at raw[c*384:(c+1)*384],
                 byte j holds nibbles of rows 2j (lo) and 2j+1 (hi).
    """
    n, n_blocks = scales_e8m0.shape
    assert n == 768
    n_cols = n_blocks * 32
    scales_km = scales_e8m0.T.reshape(n_blocks, 12, 64).astype(np.uint8).view(np.int8).copy()
    if alive_bitmap is None:
        alive_mask = np.ones(n_cols, dtype=bool)
    else:
        bm = np.asarray(alive_bitmap, dtype=np.uint64)
        alive_mask = np.unpackbits(bm.view(np.uint8), bitorder="little")[:n_cols].astype(bool)
    alive_idx = np.nonzero(alive_mask)[0]
    n_alive = len(alive_idx)
    col_rank = np.zeros(n_cols, dtype=np.uint16)
    col_rank[alive_idx] = np.arange(n_alive, dtype=np.uint16)
    raw = np.empty(n_alive * 384, dtype=np.uint8)
    for r in range(n_alive):
        col = nibbles[:, r] if alive_bitmap is not None else nibbles[:, alive_idx[r]]
        raw[r * 384 : (r + 1) * 384] = col[0::2] | (col[1::2] << 4)
    return scales_km, col_rank, raw


def pack_tans_mxfp4_w2_zskip(
    nibbles: np.ndarray,
    scales_e8m0: np.ndarray,
    table: TansTable | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, TansTable]:
    """Pack MXFP4 w2 [768, n_blocks, 32] in K-major zero-skip tANS format.

    Returns:
      lut_i32:    [1024] int32
      scales_i8:  [n_blocks, 12, 64] int8 (raw E8M0 scales, layout [kb, r, tid])
      col_off:    [n_blocks * 32] int32 (stream word offset per column k)
      stream_i32: [stream_len] int32 (wave64-interleaved per-column u32 tiles + 2 sentinel rows)
      table:      TansTable
    """
    n, n_blocks, blk_sz = nibbles.shape
    assert n == 768 and blk_sz == 32
    if table is None:
        table = TansTable.from_symbols(nibbles, alphabet_size=16)

    scales_km = scales_e8m0.T.reshape(n_blocks, 12, 64).astype(np.uint8).view(np.int8).copy()
    n_cols = n_blocks * 32
    nibs_km = nibbles.reshape(12, 64, n_cols)
    col_off = np.empty(n_cols, dtype=np.int32)
    chunks: list[np.ndarray] = []
    cur = 0
    for k in range(n_cols):
        col_off[k] = cur
        tile = _pack_kmajor_col_wave64_u32(nibs_km[:, :, k], table)
        chunks.append(tile)
        cur += tile.size
    chunks.append(np.zeros(128, dtype=np.uint32))  # +2 sentinel rows once at stream end
    stream_u32 = np.concatenate(chunks)
    return table.lut.view(np.int32), scales_km, col_off, stream_u32.view(np.int32), table


def pack_tans_bf16_w2_zskip(
    w_bf16_u16: np.ndarray,
    table: TansTable | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, TansTable]:
    """Pack BF16 w2 [N, K] (N multiple of 768) in K-major zero-skip tANS format.

    Returns:
      lut_i32:    [1024] int32
      col_off:    [K, N/768] int32 (stream word offset per (k, n_tile))
      stream_i32: [stream_len] int32 (wave64-interleaved per-(k, n_tile) u32 tiles + 2 sentinel rows)
      sm_i32:     [K, N/768, 64, 3] int32 (packed 12 bytes/lane = 3 x i32)
      table:      TansTable
    """
    n, k = w_bf16_u16.shape
    assert n % 768 == 0
    n_tiles = n // 768
    exps = ((w_bf16_u16 >> np.uint16(7)) & np.uint16(0xFF)).astype(np.uint8)
    sign = ((w_bf16_u16 >> np.uint16(15)) & np.uint16(1)).astype(np.uint8)
    mant = (w_bf16_u16 & np.uint16(0x7F)).astype(np.uint8)
    sm = ((sign << np.uint8(7)) | mant).astype(np.uint8)

    if table is None:
        table = TansTable.from_symbols(exps, alphabet_size=256)

    exps_km = exps.reshape(n_tiles, 12, 64, k)
    sm_km = sm.reshape(n_tiles, 12, 64, k).transpose(3, 0, 2, 1).copy()  # [K, n_tiles, 64, 12] u8
    sm_i32 = sm_km.view(np.int32).reshape(k, n_tiles, 64, 3)

    col_off = np.empty((k, n_tiles), dtype=np.int32)
    chunks: list[np.ndarray] = []
    cur = 0
    for ki in range(k):
        for nt in range(n_tiles):
            col_off[ki, nt] = cur
            tile = _pack_kmajor_col_wave64_u32(exps_km[nt, :, :, ki], table)
            chunks.append(tile)
            cur += tile.size
    chunks.append(np.zeros(128, dtype=np.uint32))  # +2 sentinel rows once at stream end
    stream_u32 = np.concatenate(chunks)
    return table.lut_bf16.view(np.int32), col_off, stream_u32.view(np.int32), sm_i32, table


def dequant_mxfp4_ref(nibbles: np.ndarray, scales_e8m0: np.ndarray) -> np.ndarray:
    """Bit-exact FP32 reference dequantization of MXFP4 [N, n_blocks, 32]."""
    n, n_blocks, _ = nibbles.shape
    out = np.empty((n, n_blocks, 32), dtype=np.float32)
    for r in range(n):
        for b in range(n_blocks):
            d = np.float32(e8m0_to_fp32_half(int(scales_e8m0[r, b])))
            out[r, b, :] = KVALUES_MXFP4[nibbles[r, b]] * d
    return out


def clamped_relu2_ref(u: np.ndarray) -> np.ndarray:
    u = np.asarray(u, dtype=np.float32)
    pos = np.maximum(0.0, 16.0 * np.tanh(u / 16.0))
    return (pos * pos).astype(np.float32)


def abliterate_ref(
    h: np.ndarray,
    r_bf16_u16: np.ndarray,
    enable: int,
    norm_preserve: int,
    alpha: float,
    tau: float,
) -> np.ndarray:
    """Exact reference for nc16_abliterate.loom on h[T, S, D] and R[S, rank, D] bf16."""
    out = h.astype(np.float32).copy()
    if enable == 0:
        return out
    r_f32 = bf16_u16_to_f32(r_bf16_u16)
    t_dim, s_dim, _ = out.shape
    rank = r_f32.shape[1]
    for t in range(t_dim):
        for s in range(s_dim):
            vec = out[t, s].copy()
            norm2_orig = float(np.dot(vec, vec))
            modified = False
            for k in range(rank):
                rk = r_f32[s, k]
                proj = float(np.dot(vec, rk))
                excess = proj - tau
                if excess > 0.0:
                    vec = vec - np.float32(alpha * excess) * rk
                    modified = True
            if modified and norm_preserve != 0:
                norm2_new = float(np.dot(vec, vec))
                if norm2_new > 1e-12:
                    vec = vec * np.float32(math.sqrt(norm2_orig / norm2_new))
            out[t, s] = vec
    return out


def pack_lm_head_cs_q4(
    w_bf16_u16: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack BF16 output.weight [V, K] (K multiple of 128) into coalesced wave64
    Q4_G128 Cauchy-Schwarz screen buffers for kernels/gpu/nc16_lm_head_cs.loom.

    Uses sign-flipped 2-pass LLSQ signed 4-bit quantization ([-8..+7] stored as
    unsigned [0..15] = q + 8) with split-half nibble packing (lo=0..15, hi=16..31)
    and true f16-dequantized residual L2 radius:
      rad[r] = 1.0005 * ||W_r - Q_r||_2 + 0.0005 * ||W_r||_2 + 1e-6

    Returns:
      q4_nib:   [ceil(V/64), K/128, 4, 64, 4] int32 (128-bit coalesced, 32 nibs/load)
      q4_scale: [ceil(V/64), K/128, 64] float16
      rad_f32:  [V] float32
    """
    v, k = w_bf16_u16.shape
    assert k % 128 == 0
    n_blk = k // 128
    n_grp = (v + 63) // 64

    w_f32 = bf16_u16_to_f32(w_bf16_u16)
    w_blk = w_f32.reshape(v, n_blk, 128)

    wmax = np.max(w_blk, axis=2, keepdims=True)
    wmin = np.min(w_blk, axis=2, keepdims=True)
    flip = wmax > (-wmin)
    sgn = np.where(flip, -1.0, 1.0).astype(np.float32)
    ws = np.where(flip, -w_blk, w_blk)
    s_hi = np.where(flip, -wmin, wmax) / 7.0
    s_lo = np.where(flip, wmax, -wmin) / 8.0
    s0 = np.maximum(np.maximum(s_hi, s_lo), 1e-12).astype(np.float32)

    # 3-point clip grid x 2-pass LLSQ polish for tight Cauchy-Schwarz residual radius
    best_err = np.full(s0.shape, np.inf, dtype=np.float32)
    best_sh = np.zeros(s0.shape, dtype=np.float16)
    for mult in (0.72, 0.86, 1.00):
        s = s0 * np.float32(mult)
        for _ in range(2):
            q = np.clip(np.round(ws / np.maximum(s, 1e-12)), -8.0, 7.0)
            qq = np.sum(q * q, axis=2, keepdims=True)
            wq = np.sum(ws * q, axis=2, keepdims=True)
            s = np.where((qq > 0.0) & (wq > 0.0), wq / np.maximum(qq, 1e-12), s)
        sh_c = (s * sgn).astype(np.float16)
        sf_c = sh_c.astype(np.float32)
        sa_c = np.abs(sf_c)
        q_c = np.clip(np.round(ws / np.maximum(sa_c, 1e-12)), -8.0, 7.0)
        dq_c = q_c * sf_c
        err_c = np.sum((w_blk - dq_c) ** 2, axis=2, keepdims=True)
        better = err_c < best_err
        best_err = np.where(better, err_c, best_err)
        best_sh = np.where(better, sh_c, best_sh)

    sf = best_sh.astype(np.float32)
    sa = np.abs(sf)
    qi = np.clip(np.round(ws / np.maximum(sa, 1e-12)), -8.0, 7.0).astype(np.int32)
    dq = qi.astype(np.float32) * sf

    rsq = np.sum((w_blk - dq) ** 2, axis=(1, 2), dtype=np.float64)
    wsq = np.sum(w_blk * w_blk, axis=(1, 2), dtype=np.float64)
    rad = (
        1.0005 * np.sqrt(rsq) + 0.0005 * np.sqrt(wsq) + 1e-6
    ).astype(np.float32)

    # Pack unsigned nibbles [0..15] = qi + 8 in split-half chunks of 32:
    # [V, n_blk, 4, 32] -> lo=0..15, hi=16..31 -> [V, n_blk, 4, 16] uint8
    u = (qi + 8).astype(np.uint8).reshape(v, n_blk, 4, 32)
    pk = (u[..., :16] | (u[..., 16:] << np.uint8(4))).astype(np.uint8)

    # Pad to n_grp * 64 rows and transpose to coalesced wave64 layout
    pk_pad = np.zeros((n_grp * 64, n_blk, 4, 16), dtype=np.uint8)
    pk_pad[:v] = pk
    q4_nib_u8 = pk_pad.reshape(n_grp, 64, n_blk, 4, 16).transpose(0, 2, 3, 1, 4).copy()
    q4_nib_i32 = q4_nib_u8.view(np.int32).reshape(n_grp, n_blk, 4, 64, 4)

    sc_pad = np.zeros((n_grp * 64, n_blk), dtype=np.float16)
    sc_pad[:v] = best_sh.reshape(v, n_blk)
    q4_scale = sc_pad.reshape(n_grp, 64, n_blk).transpose(0, 2, 1).copy()

    return q4_nib_i32, q4_scale, rad


def pack_lm_head_cs_q3_g64(
    w_bf16_u16: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack BF16 output.weight [V, K] (K multiple of 128) into coalesced wave64
    Q3_G64 Cauchy-Schwarz screen buffers (328.2 MB vs 416.3 MB Q4_G128 -> -21.2% DRAM!).

    Uses mid-riser symmetric 3-bit quantization (levels -3.5..+3.5 -> u in [0..7],
    q = (u - 3.5) * scale) with 3-point clip grid x 2-pass LLSQ polish per 64-weight
    block, packed cleanly into 3 x b128 (12 x u32 = 384 bits) per 128-weight superblock:
      - 4 chunks of 32 weights per superblock; each 32-weight chunk is 3 x u32:
          w0 = sum_{i=0..9} (u[i] << 3*i) | ((u[10] & 3) << 30)
          w1 = (u[10] >> 2) | sum_{i=0..9} (u[11+i] << (1 + 3*i)) | ((u[21] & 1) << 31)
          w2 = (u[21] >> 1) | sum_{i=0..9} (u[22+i] << (2 + 3*i))
      - Coalesced layout:
          q3_pack:  [ceil(V/64), K/128, 3, 64, 4] int32  (3 x 128-bit coalesced loads/superblock)
          q3_scale: [ceil(V/64), K/128, 64, 2] float16   (1 x 32-bit coalesced load = 2 f16 scales)
          rad_f32:  [V] float32 (exact Cauchy-Schwarz residual L2 radius)
    """
    v, k = w_bf16_u16.shape
    assert k % 128 == 0
    n_blk64 = k // 64
    n_sblk = k // 128
    n_grp = (v + 63) // 64

    w_f32 = bf16_u16_to_f32(w_bf16_u16)
    w_blk = w_f32.reshape(v, n_blk64, 64)

    amax = np.max(np.abs(w_blk), axis=2, keepdims=True)
    s0 = np.maximum(amax / 3.5, 1e-12).astype(np.float32)

    best_err = np.full(s0.shape, np.inf, dtype=np.float32)
    best_sh = np.zeros(s0.shape, dtype=np.float16)
    for mult in (0.72, 0.86, 1.00):
        s = s0 * np.float32(mult)
        for _ in range(2):
            u = np.clip(np.round(w_blk / np.maximum(s, 1e-12) + 3.5), 0.0, 7.0)
            q = u - 3.5
            qq = np.sum(q * q, axis=2, keepdims=True)
            wq = np.sum(w_blk * q, axis=2, keepdims=True)
            s = np.where((qq > 0.0) & (wq > 0.0), wq / np.maximum(qq, 1e-12), s)
        sh_c = s.astype(np.float16)
        sf_c = sh_c.astype(np.float32)
        u_c = np.clip(np.round(w_blk / np.maximum(sf_c, 1e-12) + 3.5), 0.0, 7.0)
        dq_c = (u_c - 3.5) * sf_c
        err_c = np.sum((w_blk - dq_c) ** 2, axis=2, keepdims=True)
        better = err_c < best_err
        best_err = np.where(better, err_c, best_err)
        best_sh = np.where(better, sh_c, best_sh)

    sf = best_sh.astype(np.float32)
    ui = np.clip(np.round(w_blk / np.maximum(sf, 1e-12) + 3.5), 0.0, 7.0).astype(np.uint32)
    dq = (ui.astype(np.float32) - 3.5) * sf

    rsq = np.sum((w_blk - dq) ** 2, axis=(1, 2), dtype=np.float64)
    wsq = np.sum(w_blk * w_blk, axis=(1, 2), dtype=np.float64)
    rad = (
        1.0005 * np.sqrt(rsq) + 0.0005 * np.sqrt(wsq) + 1e-6
    ).astype(np.float32)

    # Pack 128 weights per superblock into 4 x 3 = 12 u32 words -> reshaped to [3, 4] u32
    u_ch = ui.reshape(v, n_sblk, 4, 32)
    w0 = np.zeros((v, n_sblk, 4), dtype=np.uint32)
    w1 = np.zeros((v, n_sblk, 4), dtype=np.uint32)
    w2 = np.zeros((v, n_sblk, 4), dtype=np.uint32)
    for i in range(10):
        w0 |= u_ch[..., i] << np.uint32(3 * i)
    w0 |= (u_ch[..., 10] & np.uint32(3)) << np.uint32(30)
    w1 |= u_ch[..., 10] >> np.uint32(2)
    for i in range(10):
        w1 |= u_ch[..., 11 + i] << np.uint32(1 + 3 * i)
    w1 |= (u_ch[..., 21] & np.uint32(1)) << np.uint32(31)
    w2 |= u_ch[..., 21] >> np.uint32(1)
    for i in range(10):
        w2 |= u_ch[..., 22 + i] << np.uint32(2 + 3 * i)

    # Stack [V, n_sblk, 4, 3] -> flatten last 2 dims -> [V, n_sblk, 3, 4] u32 (3 b128 loads!)
    words12 = np.stack([w0, w1, w2], axis=-1).reshape(v, n_sblk, 3, 4)
    w_pad = np.zeros((n_grp * 64, n_sblk, 3, 4), dtype=np.uint32)
    w_pad[:v] = words12
    q3_pack = (
        w_pad.reshape(n_grp, 64, n_sblk, 3, 4)
        .transpose(0, 2, 3, 1, 4)
        .copy()
        .view(np.int32)
    )

    sc_pad = np.zeros((n_grp * 64, n_sblk, 2), dtype=np.float16)
    sc_pad[:v] = best_sh.reshape(v, n_sblk, 2)
    q3_scale = sc_pad.reshape(n_grp, 64, n_sblk, 2).transpose(0, 2, 1, 3).copy()

    return q3_pack, q3_scale, rad
