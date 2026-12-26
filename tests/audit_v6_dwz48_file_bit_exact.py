#!/usr/bin/env python3
"""Scratch audit: is the v6.nc16 DWZ-48 *payload* bit-exact, or is the GPU kernel wrong?

Reads the streams as stored in the file, rebuilds the per-tensor BFK2_V5 table
deterministically from the source safetensors (same call the packer makes), then
runs the CPU dwz_decode over the FILE payload and compares to the source bytes.

If the CPU decode of the file payload is bit-exact, the file is good and the GPU
kernel is at fault. If it is not, the packing or the table selection is at fault.
"""
from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "packer"))

from engine.archive import Nc16Archive, tensor_stream2_off, NC16_STREAM_ALIGN  # noqa: E402
import pack_v6 as v6  # noqa: E402

MODEL = Path("/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v6.nc16")
SRC = Path("/home/q/Downloads/NemoChonk-Nano-95B-A7B-MXFP4/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL")


def align_up(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def main() -> int:
    names = sys.argv[1:]
    arc = Nc16Archive(MODEL, use_o_direct=False)
    src = v6.SafetensorsIndex(str(SRC))
    tans = v6.load_tans()
    dwz = v6.load_dwz()
    fh = MODEL.open("rb")

    def rd(off: int, nbytes: int) -> bytes:
        fh.seek(off)
        return fh.read(nbytes)

    rc_all = 0
    for name in names:
        td = arc.dense_toc[name]
        n, k = int(td.shape[0]), int(td.shape[1])
        base = int(td.file_offset)
        col_off_off = base
        col_ml_off = base + align_up(k * 4, NC16_STREAM_ALIGN)
        base_col_off = col_ml_off + align_up(k * 2, NC16_STREAM_ALIGN)
        s1_off = base + int(td.stream1_off)
        s2_off = base + tensor_stream2_off(td)

        col_off = (ctypes.c_uint32 * k).from_buffer_copy(rd(col_off_off, k * 4))
        col_ml = (ctypes.c_uint16 * k).from_buffer_copy(rd(col_ml_off, k * 2))
        base_col = (ctypes.c_uint8 * k).from_buffer_copy(rd(base_col_off, k))
        n_tiles = (n // 64) // 16
        s1_bytes = int(td.stream1_bytes)
        stream = (ctypes.c_uint32 * (s1_bytes // 4)).from_buffer_copy(rd(s1_off, s1_bytes))
        sm6_len = k * n_tiles * 192
        sm6 = (ctypes.c_uint32 * sm6_len).from_buffer_copy(rd(s2_off, sm6_len * 4))

        raw = src.read_bytes(name)
        tbl, fresh_base = v6.build_dwz48_table(tans, dwz, raw, n, k)
        base_matches = bytes(base_col) == fresh_base

        rec = (ctypes.c_uint16 * (n * k))()
        rc = dwz.dwz_decode(ctypes.byref(tbl), n, k, base_col, col_off, col_ml,
                            stream, s1_bytes // 4, sm6, rec)
        got = bytes(rec)
        exact = got == raw
        if not exact:
            a = np.frombuffer(got, dtype=np.uint16)
            b = np.frombuffer(raw, dtype=np.uint16)
            diff = a != b
            cols = int(np.unique(np.nonzero(diff.reshape(n, k))[1]).size)
            rc_all = 1
            print(f"{name} [{n}x{k}] rc={rc} base_col_rebuild_match={base_matches} "
                  f"BIT_EXACT=NO differing={int(diff.sum())}/{a.size} cols={cols}")
        else:
            print(f"{name} [{n}x{k}] rc={rc} base_col_rebuild_match={base_matches} "
                  f"BIT_EXACT=YES ({len(raw)} B)")
    fh.close()
    arc.close()
    return rc_all


if __name__ == "__main__":
    sys.exit(main())
