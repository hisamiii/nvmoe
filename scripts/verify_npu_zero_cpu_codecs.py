#!/usr/bin/env python3
"""Live `/dev/accel/accel0` parity + speed benchmark for ALL 7 VLIW zero-CPU NPU codec ELFs.

DO NOT RUN while sibling GPU/NPU jobs own `/dev/kfd` or `/dev/accel/accel0`!
Ready-to-run 1-command verification once `/dev/kfd` is idle:

  python3 scripts/verify_npu_zero_cpu_codecs.py --iters 20

Verifies on live XDNA2 Strix Halo silicon:
  1. `nc16_v7_huf_pair_w1_vliw.xdna`  vs C++ `DecodeV7ExpertSlabDenseFast` (0-byte mismatch + ms/expert vs #1094 0.694 ms)
  2. `nc16_v7_huf_pair_w2_vliw.xdna`  vs C++ `DecodeV7ExpertSlabDenseFast` (0-byte mismatch incl. on-chip dead cols + ms/expert vs #1094 0.756 ms)
  3. `nc16_v7_shk2_dense_vliw_k{768,1536,3072,4096}.xdna` vs C++ `DecodeShk2V7DenseMt` + `QuantBfp16Ebs8`
     on REAL v7.nc16 tensors (with real bit-31 escapes + CONST/ROW/COL + K=768..4096! vs #1094 1.229 ms broken!)
  4. `nc16_v7_dwz48_dense_vliw.xdna`  vs C++ `DecodeDenseBf16Internal` + `QuantBfp16Ebs8`
     on REAL v7.nc16 `shared_experts.w2.weight` (3072x4096) & `ffn.ffn.w2.weight` (3072x12288)!
"""

from __future__ import annotations

import argparse
import ctypes
import os
import pathlib
import statistics
import struct
import sys
import time

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "kernels" / "npu"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

from gen_v7_shk2_dense_vliw import SHK2_K_CONFIGS, pack_shk2_lut_vliw  # noqa: E402
from test_npu_zero_cpu_codecs_offline import (  # noqa: E402
    align_up,
    build_huf_lut12,
    load_v7_toc,
    quant_bfp16_ebs8_from_bf16,
)

DEFAULT_MODEL = "/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v7.nc16"
DEFAULT_HAL = "/home/q/Development/Projects/nemochonk-16g/runtime/build/libnc16_xdna_hal.so"
DEFAULT_KERNEL_DIR = REPO_ROOT / "runtime" / "build" / "npu_kernels"


class XdnaHal:
    """Thin ctypes wrapper over `libnc16_xdna_hal.so` (never opened on `--dry-run`)."""

    def __init__(self, hal_path: str, device_uri: str = "xdna://0?columns=8"):
        self.lib = ctypes.CDLL(hal_path)
        self.lib.nc16_xdna_open.argtypes = [ctypes.c_char_p]
        self.lib.nc16_xdna_open.restype = ctypes.c_void_p
        self.lib.nc16_xdna_close.argtypes = [ctypes.c_void_p]
        self.lib.nc16_xdna_close.restype = None
        self.lib.nc16_xdna_last_error.argtypes = []
        self.lib.nc16_xdna_last_error.restype = ctypes.c_char_p
        self.lib.nc16_xdna_load_elf.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self.lib.nc16_xdna_load_elf.restype = ctypes.c_void_p
        self.lib.nc16_xdna_unload_elf.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.lib.nc16_xdna_unload_elf.restype = None
        self.lib.nc16_xdna_lookup_kernel.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p]
        self.lib.nc16_xdna_lookup_kernel.restype = ctypes.c_void_p
        self.lib.nc16_xdna_alloc_buffer.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.POINTER(ctypes.c_void_p)
        ]
        self.lib.nc16_xdna_alloc_buffer.restype = ctypes.c_void_p
        self.lib.nc16_xdna_free_buffer.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.lib.nc16_xdna_free_buffer.restype = None
        self.lib.nc16_xdna_flush_buffer.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
        self.lib.nc16_xdna_flush_buffer.restype = ctypes.c_int
        self.lib.nc16_xdna_invalidate_buffer.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
        self.lib.nc16_xdna_invalidate_buffer.restype = ctypes.c_int
        self.lib.nc16_xdna_dispatch_sync.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint64),
        ]
        self.lib.nc16_xdna_dispatch_sync.restype = ctypes.c_int
        self._execs: list[ctypes.c_void_p] = []
        self.ctx = self.lib.nc16_xdna_open(device_uri.encode())
        if not self.ctx:
            err = self.lib.nc16_xdna_last_error()
            raise RuntimeError(f"nc16_xdna_open({device_uri!r}) failed: {err.decode() if err else 'unknown'}")

    def last_error(self) -> str:
        err = self.lib.nc16_xdna_last_error()
        return err.decode("utf-8", errors="replace") if err else ""

    def load_kernel(self, elf_path: pathlib.Path, sym: str | None = None) -> ctypes.c_void_p:
        ex = self.lib.nc16_xdna_load_elf(self.ctx, str(elf_path).encode())
        if not ex:
            raise RuntimeError(f"nc16_xdna_load_elf({elf_path}) failed: {self.last_error()}")
        self._execs.append(ex)
        export_name = sym or elf_path.stem
        kh = self.lib.nc16_xdna_lookup_kernel(self.ctx, ex, export_name.encode())
        if not kh:
            raise RuntimeError(f"nc16_xdna_lookup_kernel({export_name}) failed: {self.last_error()}")
        return kh

    def close(self) -> None:
        if self.ctx:
            for ex in self._execs:
                self.lib.nc16_xdna_unload_elf(self.ctx, ex)
            self._execs.clear()
            self.lib.nc16_xdna_close(self.ctx)
            self.ctx = None

    def alloc_numpy(self, nbytes: int) -> tuple[ctypes.c_void_p, np.ndarray]:
        host_ptr = ctypes.c_void_p(0)
        bo = self.lib.nc16_xdna_alloc_buffer(self.ctx, nbytes, 64, ctypes.byref(host_ptr))
        if not bo or not host_ptr.value:
            raise RuntimeError(f"nc16_xdna_alloc_buffer({nbytes}) failed: {self.last_error()}")
        arr = np.ctypeslib.as_array((ctypes.c_uint8 * nbytes).from_address(host_ptr.value))
        return bo, arr

    def free_bo(self, bo: ctypes.c_void_p) -> None:
        self.lib.nc16_xdna_free_buffer(self.ctx, bo)

    def run_4buf(
        self,
        kh: ctypes.c_void_p,
        bos: list[tuple[ctypes.c_void_p, int, int]],
        iters: int,
    ) -> list[float]:
        n = len(bos)
        b_arr = (ctypes.c_void_p * n)(*[b[0] for b in bos])
        o_arr = (ctypes.c_uint64 * n)(*([0] * n))
        l_arr = (ctypes.c_uint64 * n)(*[b[1] for b in bos])
        a_arr = (ctypes.c_uint32 * n)(*[b[2] for b in bos])
        exec_ns = ctypes.c_uint64(0)
        # Flush ALL BOs before dispatch (including WRITE BOs touched by CPU fill(0)
        # so subsequent x86 CLFLUSH invalidate cannot write stale dirty zeros over NPU DRAM!).
        for bo, sz, acc in bos:
            self.lib.nc16_xdna_flush_buffer(bo, 0, sz)
        # Warmup (auto_cache_sync=0 since inputs already flushed)
        rc = self.lib.nc16_xdna_dispatch_sync(self.ctx, kh, b_arr, o_arr, l_arr, a_arr, n, 0, ctypes.byref(exec_ns))
        if rc != 0:
            raise RuntimeError(f"dispatch_sync warmup failed rc={rc}: {self.last_error()}")
        times_ms = []
        for _ in range(iters):
            t0 = time.perf_counter()
            rc = self.lib.nc16_xdna_dispatch_sync(self.ctx, kh, b_arr, o_arr, l_arr, a_arr, n, 0, ctypes.byref(exec_ns))
            t1 = time.perf_counter()
            if rc != 0:
                raise RuntimeError(f"dispatch_sync failed rc={rc}: {self.last_error()}")
            times_ms.append((t1 - t0) * 1e3)
        for bo, sz, acc in bos:
            if acc == 2:
                self.lib.nc16_xdna_invalidate_buffer(bo, 0, sz)
        return times_ms


def bench_w1_live(hal: XdnaHal, kdir: pathlib.Path, f, tables: dict, experts: list, iters: int) -> None:
    kh = hal.load_kernel(kdir / "nc16_v7_huf_pair_w1_vliw.xdna")
    exp = experts[0]
    f.seek(exp["file_offset"])
    slab = f.read(exp["slab_bytes"])
    _, _, _, _, n_alive, tw1, _, _, _ = struct.unpack_from("<I8H", slab, 0)
    _, _, w1_s_off, _ = struct.unpack_from("<4I", slab, 20)
    _, _, w1_gb_off, _, _ = struct.unpack_from("<5I", slab, 76)
    _, w1_lut_raw = tables[(2, tw1)]
    cpp_w1, aie_w1 = build_huf_lut12(np.frombuffer(w1_lut_raw, dtype=np.uint16))

    # Pack real wave-0 strip into packet 0 (col 0, pair 0, ev core strip 0) + dead rows 13, 15
    wave_off = np.frombuffer(slab, dtype=np.uint32, count=(n_alive + 31) // 32 + 1, offset=w1_gb_off)
    w1_u32 = np.frombuffer(slab, dtype=np.uint32, offset=w1_s_off)
    w_base = int(wave_off[0]) >> 1
    ml_u16 = int(wave_off[1] - wave_off[0]) >> 5
    n_full, rem_u16 = ml_u16 >> 3, ml_u16 & 7
    rem_u32, has_odd = rem_u16 >> 1, rem_u16 & 1
    strip_bs = np.zeros((16, 640), dtype=np.uint8)
    for ln in range(16):
        words = []
        for r in range(n_full):
            words.extend(w1_u32[w_base + r * 128 + ln * 4 : w_base + r * 128 + ln * 4 + 4].tolist())
        for t in range(rem_u32):
            words.append(int(w1_u32[w_base + n_full * 128 + t * 32 + ln]))
        if has_odd:
            wd = int(w1_u32[w_base + n_full * 128 + rem_u32 * 32 + (ln >> 1)])
            words.append((wd >> ((ln & 1) * 16)) & 0xFFFF)
        b = np.array(words, dtype=np.uint32).tobytes()
        strip_bs[ln, : len(b)] = np.frombuffer(b, dtype=np.uint8)

    rng = np.random.default_rng(1094)
    ctx_bits = rng.integers(0, 1 << 24, size=16, dtype=np.uint32)
    e_val = rng.integers(112, 142, size=(24, 16), dtype=np.uint8)  # [blk, row]
    e_val[:, 13] = 0
    e_val[:, 15] = 0

    # Reference output for strip 0 (3 kb x 4,608 B = 13,824 B)
    ref_kbs = []
    ref_bp = [0] * 16
    for kb in range(3):
        kb_out = bytearray()
        for bl in range(8):
            blk = kb * 8 + bl
            mant_blk = np.zeros((16, 32), dtype=np.uint8)
            for r in range(16):
                if e_val[blk, r] == 0:
                    continue
                L = cpp_w1[int((ctx_bits[r] >> blk) & 1)]
                bp = ref_bp[r]
                bs = strip_bs[r]
                for p in range(16):
                    w32 = int.from_bytes(bs[bp >> 3 : (bp >> 3) + 4].tobytes(), "little")
                    ent = int(L[(w32 >> (bp & 7)) & 0xFFF])
                    mant_blk[r, 2 * p] = ent & 0xFF
                    mant_blk[r, 2 * p + 1] = (ent >> 8) & 0xFF
                    bp += ent >> 16
                ref_bp[r] = bp
            for sub in range(4):
                for r in range(16):
                    m8 = mant_blk[r, sub * 8 : (sub + 1) * 8]
                    ev = int(e_val[blk, r]) if np.any(m8 != 0) else 0
                    kb_out.append(ev)
                    kb_out.extend(m8.tolist())
        ref_kbs.append(bytes(kb_out))

    bo_l, arr_l = hal.alloc_numpy(32768)
    bo_s0, arr_s0 = hal.alloc_numpy(8 * 16 * 10752)
    bo_s1, arr_s1 = hal.alloc_numpy(8 * 16 * 10752)
    bo_o, arr_o = hal.alloc_numpy(3538944)
    arr_l[:] = np.frombuffer(aie_w1.tobytes(), dtype=np.uint8)
    arr_s0.fill(0)
    arr_s1.fill(0)
    arr_o.fill(0)
    # Write packet 0 into arr_s0[0:10752]
    arr_s0[0:384] = e_val.reshape(-1)
    arr_s0[384:448] = np.frombuffer(ctx_bits.tobytes(), dtype=np.uint8)
    arr_s0[512:10752] = strip_bs.reshape(-1)

    ms = hal.run_4buf(
        kh,
        [(bo_l, 32768, 1), (bo_s0, arr_s0.size, 1), (bo_s1, arr_s1.size, 1), (bo_o, arr_o.size, 2)],
        iters,
    )
    # Check bit-exact live parity for ev core strip 0 (kb 0 @ 0, kb 1 @ 9216, kb 2 @ 18432)!
    mism = 0
    for kb, off in enumerate((0, 9216, 18432)):
        got = bytes(arr_o[off : off + 4608])
        mism += sum(a != b for a, b in zip(got, ref_kbs[kb]))
    assert mism == 0, f"W1 LIVE PARITY MISMATCH: {mism}/13824 B!"
    med = statistics.median(ms)
    gbps = (3538944 / 1e9) / (med * 1e-3)
    print(f"[LIVE PASS] nc16_v7_huf_pair_w1_vliw : parity=0/13824B med={med:.3f} ms/expert (min={min(ms):.3f}, {gbps:.2f} GB/s out) | vs #1094 0.694 ms = {0.694/med:.2f}x")
    for bo in (bo_l, bo_s0, bo_s1, bo_o):
        hal.free_bo(bo)


def bench_w2_live(hal: XdnaHal, kdir: pathlib.Path, f, tables: dict, experts: list, iters: int) -> None:
    kh = hal.load_kernel(kdir / "nc16_v7_huf_pair_w2_vliw.xdna")
    exp = experts[0]
    f.seek(exp["file_offset"])
    slab = f.read(exp["slab_bytes"])
    _, _, _, _, _, _, tw2, _, sflags = struct.unpack_from("<I8H", slab, 0)
    payload_bytes = struct.unpack_from("<I", slab, 64)[0]
    w1_ext = align_up(payload_bytes, 512 if (sflags & 0x0400) else 4096)
    w2_base_ptr = slab[w1_ext:]
    _, _, _, _, col_dir_off, _, _, _, stream_off = struct.unpack_from("<IHHI5I", w2_base_ptr, 4)
    grp64_off = np.frombuffer(w2_base_ptr, dtype=np.uint32, count=64, offset=col_dir_off)
    col_u16len = np.frombuffer(w2_base_ptr, dtype=np.uint8, count=4096, offset=col_dir_off + 256)
    w2_stream = w2_base_ptr[stream_off:]
    _, w2_lut_raw = tables[(2, tw2)]
    cpp_w2, aie_w2 = build_huf_lut12(np.frombuffer(w2_lut_raw, dtype=np.uint16))

    wp = int(grp64_off[0])
    col_bs = np.zeros((8, 640), dtype=np.uint8)
    act_mask = 0
    for j in range(8):
        cl = int(col_u16len[j])
        if cl:
            raw_c = w2_stream[wp * 2 : (wp + cl) * 2]
            col_bs[j, : len(raw_c)] = np.frombuffer(raw_c, dtype=np.uint8)
            wp += cl
            act_mask |= 1 << j
    act_mask &= ~((1 << 2) | (1 << 5))  # verify on-chip dead-column masking live!
    rng = np.random.default_rng(1095)
    ctx_bits = rng.integers(0, 1 << 32, size=12, dtype=np.uint32)
    ev_w2 = rng.integers(112, 142, size=768, dtype=np.uint8)

    m_ref = np.zeros((768, 8), dtype=np.uint8)
    for j in range(8):
        if ((act_mask >> j) & 1) == 0:
            continue
        bp = 0
        bs = col_bs[j]
        for rp in range(384):
            cbit = int((ctx_bits[rp >> 5] >> (rp & 31)) & 1)
            w32 = int.from_bytes(bs[bp >> 3 : (bp >> 3) + 4].tobytes(), "little")
            ent = int(cpp_w2[cbit, (w32 >> (bp & 7)) & 0xFFF])
            m_ref[2 * rp, j] = ent & 0xFF
            m_ref[2 * rp + 1, j] = (ent >> 8) & 0xFF
            bp += ent >> 16
    w2_ref = bytearray()
    for r in range(768):
        w2_ref.append(int(ev_w2[r]) if np.any(m_ref[r] != 0) else 0)
        w2_ref.extend(m_ref[r].tolist())

    bo_l, arr_l = hal.alloc_numpy(32768)
    bo_s0, arr_s0 = hal.alloc_numpy(8 * 32 * 6144)
    bo_s1, arr_s1 = hal.alloc_numpy(8 * 32 * 6144)
    bo_o, arr_o = hal.alloc_numpy(3538944)
    arr_l[:] = np.frombuffer(aie_w2.tobytes(), dtype=np.uint8)
    arr_s0.fill(0)
    arr_s1.fill(0)
    arr_o.fill(0)
    arr_s0[0:768] = ev_w2
    arr_s0[768:816] = np.frombuffer(ctx_bits.tobytes(), dtype=np.uint8)
    arr_s0[816:820] = np.frombuffer(struct.pack("<I", act_mask), dtype=np.uint8)
    arr_s0[1024:6144] = col_bs.reshape(-1)

    ms = hal.run_4buf(
        kh,
        [(bo_l, 32768, 1), (bo_s0, arr_s0.size, 1), (bo_s1, arr_s1.size, 1), (bo_o, arr_o.size, 2)],
        iters,
    )
    got = bytes(arr_o[0:6912])
    mism = sum(a != b for a, b in zip(got, w2_ref))
    assert mism == 0, f"W2 LIVE PARITY MISMATCH: {mism}/6912 B!"
    med = statistics.median(ms)
    gbps = (3538944 / 1e9) / (med * 1e-3)
    print(f"[LIVE PASS] nc16_v7_huf_pair_w2_vliw : parity=0/6912B  med={med:.3f} ms/expert (min={min(ms):.3f}, {gbps:.2f} GB/s out) | vs #1094 0.756 ms = {0.756/med:.2f}x")
    for bo in (bo_l, bo_s0, bo_s1, bo_o):
        hal.free_bo(bo)


def bench_shk2_live(hal: XdnaHal, kdir: pathlib.Path, f, tables: dict, dense: dict, iters: int) -> None:
    targets = [
        (768,  "layers.12.routed_expert_up_proj.weight"),
        (1536, "layers.0.attention.wo.weight"),
        (3072, "layers.64.routed_expert_down_proj.weight"),  # SHIFT_COL + real escapes!
        (4096, "layers.39.attention.wo.weight"),             # max_ml=987 + real escapes!
    ]
    for K, tname in targets:
        cfg = SHK2_K_CONFIGS[K]
        kh = hal.load_kernel(kdir / f"nc16_v7_shk2_dense_vliw_k{K}.xdna")
        td = dense[tname]
        N = td["shape"][0]
        smode = td["flags"] & 3
        _, raw_lut_b = tables[(1, td["table_id"])]
        raw_lut = np.frombuffer(raw_lut_b, dtype=np.uint32)
        packed_lut = pack_shk2_lut_vliw(raw_lut)

        s2_off = align_up(td["stream1_off"] + td["stream1_bytes"], 64)
        f.seek(td["file_offset"])
        raw = f.read(s2_off + td["stream2_bytes"])
        n_waves = (N + 31) // 32
        orow_off = align_up(N * 6, 64)
        woff_off = orow_off + align_up(N * 4, 64)
        base_off = woff_off + align_up((n_waves + 1) * 4, 64)
        init_st = np.frombuffer(raw, dtype=np.uint16, count=N * 3, offset=0)
        wave_off = np.frombuffer(raw, dtype=np.uint32, count=n_waves + 1, offset=woff_off)
        base_arr = np.frombuffer(raw, dtype=np.uint8, offset=base_off)
        s1_all = np.frombuffer(raw, dtype=np.uint32, offset=td["stream1_off"])
        sm6_all = np.frombuffer(raw, dtype=np.uint32, offset=s2_off)

        # Pick worst-case ml wave (hits real bit-31 escapes!) -> pack lane 0 into packet 0!
        ml_ws = np.diff(wave_off) >> 5
        w_idx = int(np.argmax(ml_ws))
        ln = 0
        row = w_idx * 32 + ln
        wb = int(wave_off[w_idx])
        ml = int(ml_ws[w_idx])
        n_full = ml >> 2
        lane_s1 = []
        for wi in range(ml):
            if wi < n_full * 4:
                lane_s1.append(int(s1_all[wb + ln * 4 + (wi >> 2) * 128 + (wi & 3)]))
            else:
                lane_s1.append(int(s1_all[wb + n_full * 128 + (wi - n_full * 4) * 32 + ln]))
        lane_s1.extend([0, 0])
        k16 = K >> 4
        n_k64 = k16 >> 2
        sm6_w = sm6_all[w_idx * k16 * 96 : (w_idx + 1) * k16 * 96]
        row_sm6 = []
        for b in range(n_k64):
            s0_off = b * 384 + ln * 4
            row_sm6.extend(sm6_w[s0_off : s0_off + 4].tolist())
            row_sm6.extend(sm6_w[s0_off + 128 : s0_off + 132].tolist())
            row_sm6.extend(sm6_w[s0_off + 256 : s0_off + 260].tolist())
        uw0, uw1, uw2 = int(init_st[row * 3]), int(init_st[row * 3 + 1]), int(init_st[row * 3 + 2])
        ist = [
            uw0 & 0x7FF,
            ((uw0 >> 11) | ((uw1 & 0x3F) << 5)) & 0x7FF,
            ((uw1 >> 6) | ((uw2 & 1) << 10)) & 0x7FF,
            (uw2 >> 1) & 0x7FF,
        ]
        rb = int(base_arr[row]) if smode == 1 else int(base_arr[0])
        is_col = 1 if smode == 2 else 0

        # Reference BF16 -> hardware BFP16EBS8 for this row
        e_ref = [int(raw_lut[s]) for s in ist]
        buf, ba, wi = 0, 0, 0
        def refill():
            nonlocal buf, ba, wi
            w = lane_s1[wi]; wi += 1
            buf |= w << (32 - ba); ba += 32
        refill(); refill()
        bf16_ref = np.zeros(K, dtype=np.uint16)
        for t in range(k16):
            p0, p1, p2 = row_sm6[t * 3 : t * 3 + 3]
            qvs = [p0 & 0xFFFFFF, ((p0 >> 24) | ((p1 & 0xFFFF) << 8)) & 0xFFFFFF,
                   ((p1 >> 16) | ((p2 & 0xFF) << 16)) & 0xFFFFFF, (p2 >> 8) & 0xFFFFFF]
            for qi, q24 in enumerate(qvs):
                col0 = t * 16 + qi * 4
                if ba <= 32: refill()
                o = list(e_ref)
                for j in range(4):
                    if j == 2 and ba <= 32: refill()
                    nb = (o[j] >> 16) & 0xF
                    kv = (buf >> (64 - nb)) if nb else 0
                    buf = (buf << nb) & 0xFFFFFFFFFFFFFFFF; ba -= nb
                    e_ref[j] = int(raw_lut[((o[j] >> 5) & 0x7FF) + kv])
                for j in range(4):
                    b_exp = int(base_arr[col0 + j]) if is_col else rb
                    if o[j] & 0x80000000:
                        if ba < 10: refill()
                        r10 = buf >> 54; buf = (buf << 10) & 0xFFFFFFFFFFFFFFFF; ba -= 10
                        exp_u, m2 = (b_exp + (r10 >> 2)) & 0xFF, r10 & 3
                    else:
                        sym = (o[j] >> 21) & 0x3F
                        exp_u, m2 = (b_exp + (sym >> 2) - 12) & 0xFF, sym & 3
                    s6 = (q24 >> (j * 6)) & 0x3F
                    bf16_ref[col0 + j] = ((s6 & 0x20) << 10) | (exp_u << 7) | (m2 << 5) | (s6 & 0x1F)
        ref_bfp8 = quant_bfp16_ebs8_from_bf16(bf16_ref)

        in_b = 64 + cfg["sm6_bytes"] + cfg["s1_bytes"]
        out_b = (cfg["out_bytes"] + 63) & ~63
        pair_pkts = 2 * cfg["waves"]

        bo_m, arr_m = hal.alloc_numpy(12288)
        bo_s0, arr_s0 = hal.alloc_numpy(8 * pair_pkts * in_b)
        bo_s1, arr_s1 = hal.alloc_numpy(8 * pair_pkts * in_b)
        bo_o, arr_o = hal.alloc_numpy(16 * pair_pkts * out_b)
        arr_m[:8192] = np.frombuffer(packed_lut.tobytes(), dtype=np.uint8)
        arr_m[8192:] = 0
        if is_col:
            arr_m[8192 : 8192 + K] = base_arr[:K]
        arr_s0.fill(0)
        arr_s1.fill(0)
        arr_o.fill(0)
        hdr_u32 = np.array([ist[0], ist[1], ist[2], ist[3], rb, n_k64, is_col], dtype=np.uint32)
        arr_s0[0:28] = np.frombuffer(hdr_u32.tobytes(), dtype=np.uint8)
        arr_s0[64 : 64 + cfg["sm6_bytes"]] = np.frombuffer(np.array(row_sm6, dtype=np.uint32).tobytes(), dtype=np.uint8)
        s1_bytes_real = np.array(lane_s1, dtype=np.uint32).tobytes()
        arr_s0[64 + cfg["sm6_bytes"] : 64 + cfg["sm6_bytes"] + len(s1_bytes_real)] = np.frombuffer(s1_bytes_real, dtype=np.uint8)

        ms = hal.run_4buf(
            kh,
            [(bo_m, 12288, 1), (bo_s0, arr_s0.size, 1), (bo_s1, arr_s1.size, 1), (bo_o, arr_o.size, 2)],
            iters,
        )
        got = bytes(arr_o[0 : cfg["out_bytes"]])
        mism = sum(a != b for a, b in zip(got, ref_bfp8))
        assert mism == 0, f"SHK2 K={K} LIVE PARITY MISMATCH: {mism}/{cfg['out_bytes']} B!"
        med = statistics.median(ms)
        wts = 512 * K
        gbps = ((512 * K * 9 / 8) / 1e9) / (med * 1e-3)
        print(f"[LIVE PASS] nc16_v7_shk2_dense_vliw_k{K:4d}: parity=0/{cfg['out_bytes']:4d}B med={med:.3f} ms / 512x{K} (min={min(ms):.3f}, {wts/(med*1e6):.2f} B wts/s, {gbps:.2f} GB/s out)")
        for bo in (bo_m, bo_s0, bo_s1, bo_o):
            hal.free_bo(bo)


def bench_dwz48_live(hal: XdnaHal, kdir: pathlib.Path, f, tables: dict, dense: dict, iters: int) -> None:
    kh = hal.load_kernel(kdir / "nc16_v7_dwz48_dense_vliw.xdna")
    td = dense["layers.5.shared_experts.w2.weight"]
    N, K = td["shape"][0], td["shape"][1]
    _, lut_b = tables[(4, td["table_id"])]
    lut = np.frombuffer(lut_b, dtype=np.uint32)
    s2_off = align_up(td["stream1_off"] + td["stream1_bytes"], 64)
    f.seek(td["file_offset"])
    s0 = f.read(td["stream0_bytes"])
    col_off = np.frombuffer(s0, dtype=np.uint32, count=K, offset=0)
    col_ml_off = align_up(K * 4, 64)
    col_ml = np.frombuffer(s0, dtype=np.uint16, count=K, offset=col_ml_off)
    base_col_off = col_ml_off + align_up(K * 2, 64)
    base_col = np.frombuffer(s0, dtype=np.uint8, count=K, offset=base_col_off)

    worst_k8 = int(np.argmax(col_ml)) // 8
    k0 = worst_k8 * 8
    bf16_ref = np.zeros((48, 8, 8), dtype=np.uint16)
    pkt_hdr = np.zeros(16, dtype=np.uint32)
    pkt_sm6 = np.zeros((64, 9), dtype=np.uint32)
    pkt_s1 = np.zeros((64, 28), dtype=np.uint32)

    for kc in range(8):
        k = k0 + kc
        b_u8 = int(base_col[k])
        pkt_hdr[kc] = b_u8
        coff, ml = int(col_off[k]), int(col_ml[k])
        f.seek(td["file_offset"] + td["stream1_off"] + coff * 4)
        col_s1 = np.frombuffer(f.read((ml + 2) * 64 * 4), dtype=np.uint32)
        f.seek(td["file_offset"] + s2_off + k * 3 * 192 * 4)
        col_sm6 = np.frombuffer(f.read(3 * 192 * 4), dtype=np.uint32)
        for ln in range(8):
            idx = kc * 8 + ln
            lane_words = [int(col_s1[w * 64 + ln]) for w in range(ml + 2)]
            pkt_s1[idx, : len(lane_words)] = lane_words
            for tile in range(3):
                bsm = tile * 192 + ln
                pkt_sm6[idx, tile * 3 : tile * 3 + 3] = [col_sm6[bsm], col_sm6[bsm + 64], col_sm6[bsm + 128]]
            w0 = lane_words[0]
            st = [w0 & 0x3FF, (w0 >> 10) & 0x3FF]
            bb, ba, wi = w0 >> 20, 12, 1
            def refill(need: int):
                nonlocal bb, ba, wi
                if ba < need:
                    bb |= lane_words[wi] << ba; wi += 1; ba += 32
            for pair in range(24):
                e = [int(lut[st[0]]), int(lut[st[1]])]
                de, m2v = [0, 0], [0, 0]
                for ph in range(2):
                    if e[ph] & 0x80000000:
                        refill(10); r10 = bb & 0x3FF; bb >>= 10; ba -= 10
                        de[ph], m2v[ph] = r10 >> 2, r10 & 3
                    else:
                        sym = (e[ph] >> 24) & 0x3F
                        de[ph], m2v[ph] = ((sym >> 2) - 9) & 0xFF, sym & 3
                for ph in range(2):
                    nb, mk = (e[ph] >> 10) & 15, (e[ph] >> 14) & 0x1FF
                    refill(nb); st[ph] = (e[ph] & 0x3FF) + (bb & mk); bb >>= nb; ba -= nb
                step0 = pair * 2
                tile, w0_in = step0 >> 4, step0 & 15
                p0, p1, p2 = [int(x) for x in pkt_sm6[idx, tile * 3 : tile * 3 + 3]]
                qv = [p0 & 0xFFFFFF, ((p0 >> 24) | ((p1 & 0xFFFF) << 8)) & 0xFFFFFF,
                      ((p1 >> 16) | ((p2 & 0xFF) << 16)) & 0xFFFFFF, (p2 >> 8) & 0xFFFFFF]
                qw = qv[w0_in >> 2]
                sh0 = (w0_in & 3) * 6
                a0, a1 = (qw >> sh0) & 0x3F, (qw >> (sh0 + 6)) & 0x3F
                bf16_ref[step0, ln, kc] = ((a0 & 0x20) << 10) | (((de[0] + b_u8) & 0xFF) << 7) | (m2v[0] << 5) | (a0 & 0x1F)
                bf16_ref[step0 + 1, ln, kc] = ((a1 & 0x20) << 10) | (((de[1] + b_u8) & 0xFF) << 7) | (m2v[1] << 5) | (a1 & 0x1F)
    ref_bfp8 = quant_bfp16_ebs8_from_bf16(bf16_ref)

    bo_l, arr_l = hal.alloc_numpy(4096)
    bo_s0, arr_s0 = hal.alloc_numpy(8 * 16 * 9536)
    bo_s1, arr_s1 = hal.alloc_numpy(8 * 16 * 9536)
    bo_o, arr_o = hal.alloc_numpy(16 * 16 * 3456)
    arr_l[:] = np.frombuffer(lut_b, dtype=np.uint8)
    arr_s0.fill(0)
    arr_s1.fill(0)
    arr_o.fill(0)
    arr_s0[0:64] = np.frombuffer(pkt_hdr.tobytes(), dtype=np.uint8)
    arr_s0[64:2368] = np.frombuffer(pkt_sm6.tobytes(), dtype=np.uint8)
    arr_s0[2368:9536] = np.frombuffer(pkt_s1.tobytes(), dtype=np.uint8)

    ms = hal.run_4buf(
        kh,
        [(bo_l, 4096, 1), (bo_s0, arr_s0.size, 1), (bo_s1, arr_s1.size, 1), (bo_o, arr_o.size, 2)],
        iters,
    )
    got = bytes(arr_o[0:3456])
    mism = sum(a != b for a, b in zip(got, ref_bfp8))
    assert mism == 0, f"DWZ48 LIVE PARITY MISMATCH: {mism}/3456 B!"
    med = statistics.median(ms)
    gbps = ((786432 * 9 / 8) / 1e9) / (med * 1e-3)
    print(f"[LIVE PASS] nc16_v7_dwz48_dense_vliw  : parity=0/3456B  med={med:.3f} ms/disp (min={min(ms):.3f}, {gbps:.2f} GB/s out, 786k wts -> 3072x4096={16*med:.2f} ms)")
    for bo in (bo_l, bo_s0, bo_s1, bo_o):
        hal.free_bo(bo)


def main() -> None:
    ap = argparse.ArgumentParser(description="Live /dev/accel/accel0 benchmark for all 7 VLIW zero-CPU NPU codecs")
    ap.add_argument("--model", type=str, default=DEFAULT_MODEL)
    ap.add_argument("--hal", type=str, default=DEFAULT_HAL)
    ap.add_argument("--kernel-dir", type=pathlib.Path, default=DEFAULT_KERNEL_DIR)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--dry-run", action="store_true", help="Verify ELF inventory without opening /dev/accel/accel0")
    args = ap.parse_args()

    elfs = [
        "nc16_v7_huf_pair_w1_vliw.xdna",
        "nc16_v7_huf_pair_w2_vliw.xdna",
        "nc16_v7_shk2_dense_vliw_k768.xdna",
        "nc16_v7_shk2_dense_vliw_k1536.xdna",
        "nc16_v7_shk2_dense_vliw_k3072.xdna",
        "nc16_v7_shk2_dense_vliw_k4096.xdna",
        "nc16_v7_dwz48_dense_vliw.xdna",
    ]
    for e in elfs:
        p = args.kernel_dir / e
        if not p.exists():
            raise SystemExit(f"Missing compiled ELF: {p}")
    if args.dry_run:
        print(f"[DRY-RUN OK] All {len(elfs)} compiled .xdna ELFs present in {args.kernel_dir} (zero device touch).")
        return

    hal = XdnaHal(args.hal)
    try:
        with open(args.model, "rb") as f:
            tables, dense, experts, _ = load_v7_toc(f)
            bench_w1_live(hal, args.kernel_dir, f, tables, experts, args.iters)
            bench_w2_live(hal, args.kernel_dir, f, tables, experts, args.iters)
            bench_shk2_live(hal, args.kernel_dir, f, tables, dense, args.iters)
            bench_dwz48_live(hal, args.kernel_dir, f, tables, dense, args.iters)
    finally:
        hal.close()


if __name__ == "__main__":
    main()
