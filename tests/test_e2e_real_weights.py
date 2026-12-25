#!/usr/bin/env python3
"""End-to-end real-weight round-trip verification for NemoChonk-16G.

Proves the COMPLETE pipeline on real weights from the 58.94 GiB NemoChonk-Nano
MXFP4 checkpoint:
  Real Safetensors -> C/Python .nc16 v3 packer (< 500 MiB artifact)
                   -> C++ runtime/uring_provider (O_DIRECT io_uring)
                   -> Live gfx1151 .loom GPU kernels (rdna://, --sanitizer=all)
                   -> Exact numerical parity vs PyTorch FP32 reference!

Real tensors verified:
  1. tok_embeddings.weight         (O_DIRECT 8 KiB row lookup -> 0 byte diff)
  2. layers.0.attention.wk.weight  ([9216, 3072] BF16 -> nc16_tans_bf16_decode 0.0 + gemv <= 1e-4)
  3. layers.5.shared_experts.w2.weight ([3072, 4096] BF16 -> nc16_tans_bf16_w2_zskip <= 1e-4)
  4. output.weight                 ([8192, 3072] BF16 -> nc16_lm_head_cs exact 0.0 top-1/top-5 + <= 1e-4)
  5. 10 real routed experts        (L05.E0..E4 + L66.E0..E4 -> nc16_tans_mxfp4_decode 0.0 +
                                    coalesced w1_act dead-neuron scatter + raw w2_zskip + combine <= 1e-4)
  6. nc16_abliterate               (3-stream residual -> 0.0 below tau + <= 1e-4 norm-preserving above tau)
"""

from __future__ import annotations

import ctypes
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
KERNELS_DIR = REPO_ROOT / "kernels" / "gpu"
PACKER_DIR = REPO_ROOT / "packer"
RUNTIME_LIB = REPO_ROOT / "runtime" / "build" / "libnc16_runtime_c.so"
LOOM_RUN = Path(
    "/home/q/Development/Scratch/loom-0.3/build/loom/src/loom/tools/loom-run/loom-run"
)

sys.path.insert(0, str(PACKER_DIR))
sys.path.insert(0, str(KERNELS_DIR))

import pack_nc16 as pnc  # noqa: E402
import tans_ref as ref  # noqa: E402

_E2M1_TORCH = torch.tensor(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=torch.float32,
)


def rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def load_uring_c() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(RUNTIME_LIB))
    lib.nc16_uring_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_uint32]
    lib.nc16_uring_open.restype = ctypes.c_void_p
    lib.nc16_uring_close.argtypes = [ctypes.c_void_p]
    lib.nc16_uring_close.restype = None
    lib.nc16_uring_read_aligned.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_void_p,
    ]
    lib.nc16_uring_read_aligned.restype = ctypes.c_int
    lib.nc16_uring_read_embed_row.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_void_p,
    ]
    lib.nc16_uring_read_embed_row.restype = ctypes.c_int
    lib.nc16_uring_get_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.nc16_uring_get_stats.restype = None
    return lib


def uring_read_bytes(ulib: ctypes.CDLL, handle: int, offset: int, length: int) -> bytes:
    buf = np.empty(length, dtype=np.uint8)
    rc = int(ulib.nc16_uring_read_aligned(handle, offset, length, buf.ctypes.data))
    assert rc == 0, f"nc16_uring_read_aligned(off={offset}, len={length}) failed rc={rc}"
    return buf.tobytes()


def torch_bf16_from_bytes(raw: bytes, shape: Tuple[int, ...]) -> torch.Tensor:
    u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape).copy()
    return torch.from_numpy(u16).view(torch.bfloat16).float()


def torch_dequant_mxfp4(w_bytes: bytes, s_bytes: bytes, rows: int, cols: int) -> torch.Tensor:
    pk = torch.from_numpy(np.frombuffer(w_bytes, dtype=np.uint8).reshape(rows, cols // 2).copy())
    sc = torch.from_numpy(np.frombuffer(s_bytes, dtype=np.uint8).reshape(rows, cols // 32).copy())
    nib = torch.empty((rows, cols), dtype=torch.long)
    nib[:, 0::2] = (pk & 0x0F).long()
    nib[:, 1::2] = (pk >> 4).long()
    vals = _E2M1_TORCH[nib]
    scales = torch.ldexp(torch.ones_like(sc, dtype=torch.float32), sc.to(torch.int32) - 127)
    return vals * scales.repeat_interleave(32, dim=1)


def _parse_binding(stdout: str, binding_idx: int, count: int, dtype) -> np.ndarray:
    marker = f"binding[{binding_idx}]: hal.buffer_view"
    idx = stdout.find(marker)
    assert idx != -1, f"Missing {marker}:\n{stdout[:500]}"
    rest = stdout[idx + len(marker) :].lstrip()
    end_idx = rest.find("binding[")
    chunk = rest if end_idx == -1 else rest[:end_idx]
    eq_pos = chunk.find("=")
    assert eq_pos != -1
    vals_str = chunk[eq_pos + 1 :].replace("...", " ").replace("[", " ").replace("]", " ")
    vals = np.fromstring(vals_str, sep=" ", dtype=dtype)
    assert len(vals) == count, f"Expected {count}, got {len(vals)}"
    return vals


def run_loom_outputs(
    loom_file: Path,
    root: str,
    wg_count: Tuple[int, int, int],
    input_values: List[str],
    input_buffers: List[Tuple[str, np.ndarray]],
    output_specs: List[Tuple[int, int, object]],
    sanitizer: str = "all",
) -> List[np.ndarray]:
    max_el = max(c for _, c, _ in output_specs)
    with tempfile.TemporaryDirectory(prefix="nc16_e2e_run_") as tmp:
        tmp_p = Path(tmp)
        cmd = [
            str(LOOM_RUN),
            str(loom_file),
            "--device=rdna",
            f"--root={root}",
            f"--sanitizer={sanitizer}",
            f"--workgroup-count={wg_count[0]},{wg_count[1]},{wg_count[2]}",
            f"--output-max-element-count={max(max_el + 16, 1024)}",
        ]
        for iv in input_values:
            cmd.append(f"--kernel-input-value={iv}")
        for bi, (spec, arr) in enumerate(input_buffers):
            bp = tmp_p / f"b{bi}.bin"
            np.ascontiguousarray(arr).tofile(bp)
            cmd.append(f"--kernel-input-buffer={spec}=@{bp}")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise AssertionError(f"loom-run failed for {root}:\n{proc.stderr}\n{proc.stdout}")
        return [_parse_binding(proc.stdout, bi, cnt, dt) for bi, cnt, dt in output_specs]


def run_loom_expect_exact(
    loom_file: Path,
    root: str,
    wg_count: Tuple[int, int, int],
    input_values: List[str],
    input_buffers: List[Tuple[str, np.ndarray]],
    expected_buffers: List[Tuple[str, np.ndarray]],
    sanitizer: str = "all",
) -> None:
    with tempfile.TemporaryDirectory(prefix="nc16_e2e_exact_") as tmp:
        tmp_p = Path(tmp)
        cmd = [
            str(LOOM_RUN),
            str(loom_file),
            "--device=rdna",
            f"--root={root}",
            f"--sanitizer={sanitizer}",
            f"--workgroup-count={wg_count[0]},{wg_count[1]},{wg_count[2]}",
            "--output-max-element-count=4",
        ]
        for iv in input_values:
            cmd.append(f"--kernel-input-value={iv}")
        for bi, (spec, arr) in enumerate(input_buffers):
            bp = tmp_p / f"in_{bi}.bin"
            np.ascontiguousarray(arr).tofile(bp)
            cmd.append(f"--kernel-input-buffer={spec}=@{bp}")
        for bi, (spec, arr) in enumerate(expected_buffers):
            bp = tmp_p / f"exp_{bi}.bin"
            np.ascontiguousarray(arr).tofile(bp)
            cmd.append(f"--expected-kernel-buffer={spec}=@{bp}")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise AssertionError(f"loom-run exact failed for {root}:\n{proc.stderr}\n{proc.stdout}")


def main() -> int:
    t0 = time.monotonic()
    print("=== NemoChonk-16G End-to-End Real-Weight Round-Trip Verification ===", flush=True)

    ulib = load_uring_c()
    idx = pnc.SafetensorsIndex(pnc.DEFAULT_MODEL_DIR)

    # 1. Pack real multi-layer .nc16 test artifact (< 500 MiB) in temp/scratch dir
    out_v_rows = 8192
    dense_list = [
        "layers.0.attention.wk.weight",
        "layers.5.shared_experts.w2.weight",
        "output.weight",
    ]
    moe_layers = [5, 66]
    moe_experts = [0, 1, 2, 3, 4]  # 2 layers x 5 experts = 10 real routed experts!

    with tempfile.TemporaryDirectory(prefix="nc16_e2e_archive_") as tmpdir:
        nc16_path = os.path.join(tmpdir, "real_weights_e2e.nc16")
        pack_stats = pnc.pack_nc16(
            model_dir=pnc.DEFAULT_MODEL_DIR,
            out_path=nc16_path,
            layers_subset=moe_layers,
            experts_subset=moe_experts,
            dense_names=dense_list,
            tensor_max_rows={"output.weight": out_v_rows},
            include_embed=True,
            embed_max_rows=512,
            include_vision=False,
        )
        file_mib = pack_stats["total_file_bytes"] / (1024.0 * 1024.0)
        assert file_mib < 500.0, f"test artifact {file_mib:.1f} MiB >= 500 MiB cap!"
        print(
            f"[1/7] Packed real .nc16 v3 artifact: {file_mib:.2f} MiB (< 500 MiB) in "
            f"{pack_stats['elapsed_sec']:.2f}s | tables={pack_stats['tans_tables_count']} | "
            f"dead_cols={pack_stats['expert_dead_cols']}/{pack_stats['expert_total_cols']}",
            flush=True,
        )

        # 2. Open via C++ UringWeightProvider (O_DIRECT io_uring!)
        uh = ulib.nc16_uring_open(nc16_path.encode("utf-8"), 1, 64)
        assert uh, "Failed to open .nc16 with O_DIRECT io_uring!"

        try:
            hdr_bytes = uring_read_bytes(ulib, uh, 0, 4096)
            hdr = pnc.Nc16GlobalHeader.from_buffer_copy(hdr_bytes)
            assert hdr.version == 3 and hdr.table_log == 10

            # Read shared 4 KiB tANS LUTs via O_DIRECT
            tbl_blob = uring_read_bytes(ulib, uh, hdr.tans_tables_offset, hdr.tans_tables_bytes)
            luts: Dict[int, np.ndarray] = {}
            pos = 0
            th_sz = ctypes.sizeof(pnc.Nc16TansTableHdr)
            for _ in range(hdr.tans_tables_count):
                th = pnc.Nc16TansTableHdr.from_buffer_copy(tbl_blob[pos : pos + th_sz])
                lut_u32 = np.frombuffer(
                    tbl_blob[pos + th_sz : pos + th_sz + 4096], dtype=np.int32
                ).copy()
                luts[int(th.table_id)] = lut_u32
                pos += pnc.align_up(th_sz + th.dtable_bytes, pnc.NC16_STREAM_ALIGN)

            # Read dense TOC & expert TOC via O_DIRECT
            dense_toc_b = uring_read_bytes(
                ulib, uh, hdr.dense_toc_offset, hdr.dense_toc_count * 128
            )
            dense_toc: Dict[str, pnc.Nc16TensorDesc] = {}
            for i in range(hdr.dense_toc_count):
                td = pnc.Nc16TensorDesc.from_buffer_copy(dense_toc_b[i * 128 : (i + 1) * 128])
                dense_toc[td.name.decode("utf-8")] = td

            exp_toc_b = uring_read_bytes(
                ulib, uh, hdr.expert_toc_offset, hdr.expert_toc_count * 64
            )
            exp_toc: List[pnc.Nc16ExpertDesc] = [
                pnc.Nc16ExpertDesc.from_buffer_copy(exp_toc_b[i * 64 : (i + 1) * 64])
                for i in range(hdr.expert_toc_count)
            ]

            # 2a. Verify O_DIRECT tok_embeddings row lookup (0 byte diff vs safetensors)
            for tok_id in (0, 1, 7, 13, 511):
                got_row = np.empty(6144, dtype=np.uint8)
                rc = int(
                    ulib.nc16_uring_read_embed_row(
                        uh, hdr.embed_offset, tok_id, hdr.embed_row_stride, 6144, got_row.ctypes.data
                    )
                )
                assert rc == 0
                ref_row = idx.read_range("tok_embeddings.weight", tok_id * 6144, 6144)
                assert got_row.tobytes() == ref_row, f"tok_embeddings row {tok_id} mismatch!"
            print("[2/7] O_DIRECT io_uring tok_embeddings row lookup (5 rows, 6144B/8KiB): 0 byte diff", flush=True)

            rng = np.random.default_rng(2026)

            # 3. Live gfx1151 nc16_tans_bf16 (decode 0.0 + full GEMV <= 1e-4) on layers.0.attention.wk.weight
            td_wk = dense_toc["layers.0.attention.wk.weight"]
            assert td_wk.codec == pnc.NC16_CODEC_BF16_TANS_W64
            wk_total_b = pnc.tensor_stream2_off(td_wk) + td_wk.stream2_bytes
            wk_blob = uring_read_bytes(ulib, uh, td_wk.file_offset, wk_total_b)
            wk_meta = np.frombuffer(wk_blob[: td_wk.stream0_bytes], dtype=np.int32).reshape(9216, 3).copy()
            wk_stream = np.frombuffer(
                wk_blob[td_wk.stream1_off : td_wk.stream1_off + td_wk.stream1_bytes], dtype=np.int32
            ).copy()
            wk_sm = np.frombuffer(
                wk_blob[pnc.tensor_stream2_off(td_wk) : wk_total_b], dtype=np.int8
            ).copy()
            wk_lut = luts[int(td_wk.table_id)]

            wk_pt = torch_bf16_from_bytes(idx.read_bytes("layers.0.attention.wk.weight"), (9216, 3072))

            # 3a. Exact 0.0 bit-exact GPU weight decode (first 256 rows = 4 wave64 groups)
            n_dec = 256
            wk_dec_exp = wk_pt[:n_dec].numpy()
            wk_dec_in = [
                ("1024xi32", wk_lut),
                (f"{n_dec}x3xi32", wk_meta[:n_dec]),
                (f"{wk_stream.size}xi32", wk_stream),
                (f"{wk_sm.size}xi8", wk_sm),
                (f"{n_dec * 3072}xf32", np.zeros((n_dec, 3072), dtype=np.float32)),
            ]
            run_loom_expect_exact(
                KERNELS_DIR / "nc16_tans_bf16.loom",
                root="nc16_tans_bf16_decode",
                wg_count=((n_dec + 127) // 128, 1, 1),
                input_values=[f"i32={n_dec}", "i32=3072", f"i32={wk_stream.size}"],
                input_buffers=wk_dec_in,
                expected_buffers=wk_dec_in[:-1] + [(f"{n_dec * 3072}xf32", wk_dec_exp)],
            )

            # 3b. Full [9216, 3072] GPU GEMV vs PyTorch F.linear
            x_wk = rng.normal(0.0, 0.25, size=(1, 3072)).astype(np.float32)
            y_wk_pt = F.linear(torch.from_numpy(x_wk), wk_pt).numpy()
            (y_wk_gpu,) = run_loom_outputs(
                KERNELS_DIR / "nc16_tans_bf16.loom",
                root="nc16_tans_bf16_gemv",
                wg_count=(9216 // 64, 1, 1),
                input_values=["i32=9216", "i32=3072", f"i32={wk_stream.size}", "i32=0"],
                input_buffers=[
                    ("3072xf32", x_wk),
                    ("1024xi32", wk_lut),
                    ("9216x3xi32", wk_meta),
                    (f"{wk_stream.size}xi32", wk_stream),
                    (f"{wk_sm.size}xi8", wk_sm),
                    ("9216xf32", np.zeros(9216, dtype=np.float32)),
                ],
                output_specs=[(5, 9216, np.float32)],
            )
            wk_err = float(np.max(np.abs(y_wk_gpu - y_wk_pt[0])))
            assert wk_err <= 1e-4, f"wk GEMV err={wk_err} > 1e-4"
            print(f"[3/7] Live gfx1151 nc16_tans_bf16 on layers.0.attention.wk [9216x3072]: decode=0.0, gemv_err={wk_err:.3e}", flush=True)

            # 4. Live gfx1151 nc16_tans_bf16_w2_zskip on real layers.5.shared_experts.w2.weight [3072, 4096]
            td_sw2 = dense_toc["layers.5.shared_experts.w2.weight"]
            assert td_sw2.codec == pnc.NC16_CODEC_BF16_W2_ZSKIP
            sw2_total_b = pnc.tensor_stream2_off(td_sw2) + td_sw2.stream2_bytes
            sw2_blob = uring_read_bytes(ulib, uh, td_sw2.file_offset, sw2_total_b)
            sw2_coff = np.frombuffer(sw2_blob[: td_sw2.stream0_bytes], dtype=np.int32).copy()
            sw2_stream = np.frombuffer(
                sw2_blob[td_sw2.stream1_off : td_sw2.stream1_off + td_sw2.stream1_bytes], dtype=np.int32
            ).copy()
            sw2_sm = np.frombuffer(
                sw2_blob[pnc.tensor_stream2_off(td_sw2) : sw2_total_b], dtype=np.int32
            ).copy()
            sw2_lut = luts[int(td_sw2.table_id)]

            sw2_pt = torch_bf16_from_bytes(idx.read_bytes("layers.5.shared_experts.w2.weight"), (3072, 4096))
            mask_sw2 = rng.random((1, 4096)) >= 0.80  # 80% exact ReLU^2 zeros
            x_sw2 = np.where(mask_sw2, rng.uniform(0.05, 1.5, size=(1, 4096)), 0.0).astype(np.float32)
            y_sw2_pt = F.linear(torch.from_numpy(x_sw2), sw2_pt).numpy()

            k_split = 16
            n_tiles = 3072 // 768
            (part_sw2,) = run_loom_outputs(
                KERNELS_DIR / "nc16_tans_bf16.loom",
                root="nc16_tans_bf16_w2_zskip",
                wg_count=(n_tiles, k_split, 1),
                input_values=["i32=4096", f"i32={sw2_stream.size}"],
                input_buffers=[
                    ("4096xf32", x_sw2),
                    ("1024xi32", sw2_lut),
                    (f"{sw2_coff.size}xi32", sw2_coff),
                    (f"{sw2_stream.size}xi32", sw2_stream),
                    (f"{sw2_sm.size}xi32", sw2_sm),
                    (f"{k_split * 3072}xf32", np.zeros(k_split * 3072, dtype=np.float32)),
                ],
                output_specs=[(5, k_split * 3072, np.float32)],
            )
            (y_sw2_gpu,) = run_loom_outputs(
                KERNELS_DIR / "nc16_tans_bf16.loom",
                root="nc16_tans_bf16_w2_zskip_combine",
                wg_count=((3072 + 255) // 256, 1, 1),
                input_values=["i32=3072", f"i32={k_split}", "i32=0"],
                input_buffers=[
                    (f"{part_sw2.size}xf32", part_sw2),
                    ("3072xf32", np.zeros(3072, dtype=np.float32)),
                ],
                output_specs=[(1, 3072, np.float32)],
            )
            sw2_err = float(np.max(np.abs(y_sw2_gpu - y_sw2_pt[0])))
            assert sw2_err <= 1e-4, f"shared_experts.w2 zskip err={sw2_err} > 1e-4"
            print(f"[4/7] Live gfx1151 nc16_tans_bf16_w2_zskip on layers.5.shared_experts.w2 [3072x4096]: err={sw2_err:.3e}", flush=True)

            # 5. Live gfx1151 routed MXFP4 experts (L05.E0..E4 + L66.E0..E4) read via O_DIRECT!
            #    Verify bit-exact GPU w1 decode (0.0) + coalesced 5-expert/layer w1_act (scatter!) + w2_zskip + combine
            lat_in = rng.normal(0.0, 0.25, size=(1, 768)).astype(np.float32)
            top_w_5 = rng.uniform(0.1, 0.3, size=(1, 5)).astype(np.float32)
            top_w_5 /= top_w_5.sum(axis=-1, keepdims=True)
            top_ids_5 = np.arange(5, dtype=np.int32).reshape(1, 5)

            for ml_idx, ml in enumerate(moe_layers):
                layer_descs = [ed for ed in exp_toc if ed.layer_idx == ml]
                assert len(layer_descs) == 5
                w1_desc = np.zeros((5, 8), dtype=np.int32)
                w2_desc = np.zeros((5, 8), dtype=np.int32)
                w1_meta_l, w1_st_l = [], []
                w2_sc_l, w2_co_l, w2_st_l = [], [], []
                w1_mo = w1_so = w2_co = w2_so = w2_sco = 0
                lut_w1 = None

                y_ref_pt = torch.zeros(768, dtype=torch.float32)

                for slot_i, ed in enumerate(layer_descs):
                    slab = uring_read_bytes(ulib, uh, ed.file_offset, ed.slab_bytes)
                    sh = pnc.Nc16ExpertSlabHdr.from_buffer_copy(slab[:640])
                    assert sh.magic == pnc.NC16_SLAB_MAGIC
                    assert sh.flags & pnc.NC16_SLAB_FLAG_W2_RAW_KM
                    assert sh.tbl_w2_nib == pnc.NC16_TBL_NONE
                    na = int(sh.n_alive)
                    lut_w1 = luts[int(sh.tbl_w1_nib)]

                    m1 = np.frombuffer(slab[sh.w1_meta_off : sh.w1_meta_off + sh.w1_meta_len], dtype=np.int32).reshape(na, 3).copy()
                    s1 = np.frombuffer(slab[sh.w1_stream_off : sh.w1_stream_off + sh.w1_stream_len], dtype=np.int32).copy()
                    sc2 = np.frombuffer(slab[sh.w2_scales_off : sh.w2_scales_off + sh.w2_scales_len], dtype=np.int8).copy()
                    co2 = np.frombuffer(slab[sh.w2_col_off_off : sh.w2_col_off_off + sh.w2_col_off_len], dtype=np.uint16).copy()
                    st2 = np.frombuffer(slab[sh.w2_stream_off : sh.w2_stream_off + sh.w2_stream_len], dtype=np.uint8).copy()
                    assert sh.w2_col_off_len == 4096 * 2
                    assert sh.w2_stream_len == na * 384

                    # PyTorch reference on full unstripped 4096-neuron safetensors weights!
                    e = int(ed.expert_idx)
                    w1_pt = torch_dequant_mxfp4(
                        idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight"),
                        idx.read_bytes(f"layers.{ml}.experts.{e}.w1.weight_scale"),
                        4096, 768,
                    )
                    w2_pt = torch_dequant_mxfp4(
                        idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight"),
                        idx.read_bytes(f"layers.{ml}.experts.{e}.w2.weight_scale"),
                        768, 4096,
                    )

                    # Bit-exact GPU MXFP4 decode check on L05.E0 first 128 alive rows!
                    if ml == 5 and e == 0:
                        bm_w = np.array([sh.alive_bitmap[i] for i in range(64)], dtype=np.uint64)
                        alive_idx = np.nonzero(np.unpackbits(bm_w.view(np.uint8), bitorder="little"))[0]
                        n_chk = 128
                        exp_w1_128 = w1_pt[alive_idx[:n_chk]].numpy()
                        in_dec = [
                            ("1024xi32", lut_w1),
                            (f"{n_chk}x3xi32", m1[:n_chk]),
                            (f"{s1.size}xi32", s1),
                            (f"{n_chk * 768}xf32", np.zeros((n_chk, 768), dtype=np.float32)),
                        ]
                        run_loom_expect_exact(
                            KERNELS_DIR / "nc16_tans_mxfp4.loom",
                            root="nc16_tans_mxfp4_decode",
                            wg_count=(1, 1, 1),
                            input_values=[f"i32={n_chk}", "i32=24", f"i32={s1.size}", f"i32={sh.w1_base_e8m0}"],
                            input_buffers=in_dec,
                            expected_buffers=in_dec[:-1] + [(f"{n_chk * 768}xf32", exp_w1_128)],
                        )

                    # PyTorch reference: clamped ReLU^2 -> w2
                    u_pt = w1_pt @ torch.from_numpy(lat_in[0])
                    pos_pt = torch.clamp(16.0 * torch.tanh(u_pt / 16.0), min=0.0)
                    h_pt = pos_pt * pos_pt
                    y_ref_pt += float(top_w_5[0, slot_i]) * (w2_pt @ h_pt)

                    # Build descriptor for w1_act (flag=1 -> scatter to orig_col!) &
                    # v3 raw w2_zskip (n_cols=4096 orig space; rank table u16,
                    # raw nibble bytes, K-major scales)
                    w1_desc[slot_i] = [na, w1_mo, w1_so, int(sh.w1_base_e8m0), 0, 0, 0, 1]
                    w2_desc[slot_i] = [4096, 0, 0, 0, w2_co, w2_so, w2_sco, 0]

                    w1_meta_l.append(m1); w1_st_l.append(s1)
                    w2_sc_l.append(sc2); w2_co_l.append(co2); w2_st_l.append(st2)
                    w1_mo += len(m1); w1_so += len(s1)
                    w2_co += len(co2); w2_so += len(st2); w2_sco += 128

                w1_meta_all = np.concatenate(w1_meta_l, axis=0)
                w1_st_all = np.concatenate(w1_st_l, axis=0)
                w2_sc_all = np.concatenate(w2_sc_l, axis=0)
                w2_co_all = np.concatenate(w2_co_l, axis=0)
                w2_st_all = np.concatenate(w2_st_l, axis=0)

                # Run coalesced 5-expert w1_act (with real dead-neuron scatter!)
                (h_gpu,) = run_loom_outputs(
                    KERNELS_DIR / "nc16_tans_mxfp4.loom",
                    root="nc16_tans_mxfp4_w1_act",
                    wg_count=(32, 5, 1),
                    input_values=["i32=5", f"i32={len(w1_meta_all)}", f"i32={len(w1_st_all)}"],
                    input_buffers=[
                        ("768xf32", lat_in),
                        ("5xi32", top_ids_5),
                        ("40xi32", w1_desc),
                        ("1024xi32", lut_w1),
                        (f"{w1_meta_all.size}xi32", w1_meta_all),
                        (f"{w1_st_all.size}xi32", w1_st_all),
                        (f"{5 * 4096}xf32", np.zeros((1, 5, 4096), dtype=np.float32)),
                    ],
                    output_specs=[(6, 5 * 4096, np.float32)],
                )

                # Run coalesced 5-expert v3 RAW K-major zero-skip w2_zskip + combine
                (slot_out_gpu,) = run_loom_outputs(
                    KERNELS_DIR / "nc16_tans_mxfp4.loom",
                    root="nc16_tans_mxfp4_w2_raw_zskip",
                    wg_count=(32, 5, 1),
                    input_values=["i32=5", f"i32={w2_sco}", f"i32={w2_co}", f"i32={len(w2_st_all)}"],
                    input_buffers=[
                        (f"{h_gpu.size}xf32", h_gpu),
                        ("5xi32", top_ids_5),
                        ("5xf32", top_w_5),
                        ("40xi32", w2_desc),
                        ("16xi32", ref.KVALUES_MXFP4_I32),
                        (f"{w2_sc_all.size}xi8", w2_sc_all),
                        (f"{w2_co_all.size}xi16", w2_co_all),
                        (f"{w2_st_all.size}xi8", w2_st_all),
                        (f"{5 * 32 * 768}xf32", np.zeros(5 * 32 * 768, dtype=np.float32)),
                    ],
                    output_specs=[(8, 5 * 32 * 768, np.float32)],
                )
                (y_moe_gpu,) = run_loom_outputs(
                    KERNELS_DIR / "nc16_tans_mxfp4.loom",
                    root="nc16_tans_mxfp4_w2_combine",
                    wg_count=(3, 1, 1),
                    input_values=[f"i32={5 * 32}"],
                    input_buffers=[
                        (f"{slot_out_gpu.size}xf32", slot_out_gpu),
                        ("768xf32", np.zeros(768, dtype=np.float32)),
                    ],
                    output_specs=[(1, 768, np.float32)],
                )
                moe_err = float(np.max(np.abs(y_moe_gpu - y_ref_pt.numpy())))
                assert moe_err <= 1e-4, f"L{ml} MoE E2E err={moe_err} > 1e-4"
                z_pct = float(np.mean(h_gpu == 0.0)) * 100.0
                print(
                    f"[5/7] Live gfx1151 MoE L{ml:02d} (5 real experts, w1_decode=0.0, "
                    f"ReLU^2 zeros={z_pct:.1f}%): w1_act+raw_w2_zskip+combine err={moe_err:.3e}",
                    flush=True,
                )

            # 6. Live gfx1151 nc16_lm_head_cs on real output.weight [8192, 3072] read via O_DIRECT!
            td_out = dense_toc["output.weight"]
            out_total_b = pnc.tensor_stream2_off(td_out) + td_out.stream2_bytes
            out_blob = uring_read_bytes(ulib, uh, td_out.file_offset, out_total_b)
            out_meta = np.frombuffer(out_blob[: td_out.stream0_bytes], dtype=np.int32).reshape(out_v_rows, 3).copy()
            out_stream = np.frombuffer(
                out_blob[td_out.stream1_off : td_out.stream1_off + td_out.stream1_bytes], dtype=np.int32
            ).copy()
            out_sm = np.frombuffer(
                out_blob[pnc.tensor_stream2_off(td_out) : out_total_b], dtype=np.int8
            ).copy()
            out_lut = luts[int(td_out.table_id)]

            out_raw = idx.read_range("output.weight", 0, out_v_rows * 3072 * 2)
            out_u16 = np.frombuffer(out_raw, dtype=np.uint16).reshape(out_v_rows, 3072).copy()
            out_pt = torch_bf16_from_bytes(out_raw, (out_v_rows, 3072))
            q4_nib, q4_scale, rad_f32 = ref.pack_lm_head_cs_q4(out_u16)

            x_lmh = rng.normal(0.0, 1.0, size=(1, 3072)).astype(np.float32)
            x_lmh /= np.linalg.norm(x_lmh)
            for ri, row_id in enumerate([211, 1904, 4123, 6001, 7777]):
                w_u = out_pt[row_id].numpy()
                x_lmh[0] += (0.55 - 0.04 * ri) * (w_u / np.linalg.norm(w_u))
            x_lmh = (x_lmh / np.linalg.norm(x_lmh) * 45.0).astype(np.float32)

            logits_pt = F.linear(torch.from_numpy(x_lmh), out_pt).numpy()[0]
            ref_top5_ids = np.argsort(-logits_pt)[:5]
            ref_top5_vals = logits_pt[ref_top5_ids]

            cs_loom = KERNELS_DIR / "nc16_lm_head_cs.loom"
            n_shards = 64
            max_surv = 2048
            ub_out, shard_ids, shard_q, sc_init, ov_init = run_loom_outputs(
                cs_loom, "nc16_lm_head_cs_screen", (n_shards, 1, 1), [f"i32={out_v_rows}", "i32=3072"],
                [("3072xf32", x_lmh), (f"{q4_nib.size}xi32", q4_nib),
                 (f"{q4_scale.size}xf16", q4_scale), (f"{rad_f32.size}xf32", rad_f32),
                 (f"{out_v_rows}xf32", np.zeros(out_v_rows, dtype=np.float32)),
                 (f"{n_shards}xi32", np.zeros(n_shards, dtype=np.int32)),
                 (f"{n_shards}xf32", np.zeros(n_shards, dtype=np.float32)),
                 ("1xi32", np.ones(1, dtype=np.int32)),
                 ("1xi32", np.ones(1, dtype=np.int32))],
                [(4, out_v_rows, np.float32), (5, n_shards, np.int32), (6, n_shards, np.float32),
                 (7, 1, np.int32), (8, 1, np.int32)],
            )
            assert int(sc_init[0]) == 0 and int(ov_init[0]) == 0
            assert np.all(ub_out >= logits_pt - 1e-4), "Cauchy-Schwarz upper bound violated!"
            shard_logits64, _tau_top1 = run_loom_outputs(
                cs_loom, "nc16_lm_head_cs_eval_tau", (1, 1, 1),
                [f"i32={out_v_rows}", "i32=3072", f"i32={out_stream.size}", f"i32={n_shards}", "f32=-1e-4"],
                [("3072xf32", x_lmh), ("1024xi32", out_lut), (f"{out_v_rows}x3xi32", out_meta),
                 (f"{out_stream.size}xi32", out_stream), (f"{out_sm.size}xi8", out_sm),
                 (f"{n_shards}xi32", shard_ids), (f"{n_shards}xf32", shard_q),
                 ("64xf32", np.zeros(64, dtype=np.float32)), ("1xf32", np.zeros(1, dtype=np.float32))],
                [(7, 64, np.float32), (8, 1, np.float32)],
            )
            tau_top5 = np.array([float(np.sort(shard_logits64[: min(64, n_shards)])[-5]) - 1e-4], dtype=np.float32)
            surv_cnt, surv_ids, ov_f = run_loom_outputs(
                cs_loom, "nc16_lm_head_cs_collect", (64, 1, 1), [f"i32={out_v_rows}", f"i32={max_surv}"],
                [(f"{out_v_rows}xf32", ub_out), ("1xf32", tau_top5), ("1xi32", np.zeros(1, dtype=np.int32)),
                 (f"{max_surv}xi32", np.zeros(max_surv, dtype=np.int32)), ("1xi32", np.zeros(1, dtype=np.int32))],
                [(2, 1, np.int32), (3, max_surv, np.int32), (4, 1, np.int32)],
            )
            assert int(ov_f[0]) == 0
            ns = int(surv_cnt[0])
            prune_pct = (1.0 - ns / out_v_rows) * 100.0
            assert prune_pct >= 95.0, f"prune_pct={prune_pct:.2f}% < 95%"

            (short_logits,) = run_loom_outputs(
                cs_loom, "nc16_lm_head_cs_tans_eval_ids", ((max_surv + 63) // 64, 1, 1),
                [f"i32={out_v_rows}", "i32=3072", f"i32={out_stream.size}", f"i32={max_surv}"],
                [("3072xf32", x_lmh), ("1024xi32", out_lut), (f"{out_v_rows}x3xi32", out_meta),
                 (f"{out_stream.size}xi32", out_stream), (f"{out_sm.size}xi8", out_sm),
                 (f"{max_surv}xi32", surv_ids), ("1xi32", surv_cnt),
                 (f"{max_surv}xf32", np.zeros(max_surv, dtype=np.float32))],
                [(7, max_surv, np.float32)],
            )
            short_logits = short_logits[:ns]
            top5_ord = np.argsort(-short_logits)[:5]
            got_top5_ids = surv_ids[:ns][top5_ord]
            got_top5_vals = short_logits[top5_ord]
            assert np.array_equal(got_top5_ids, ref_top5_ids), f"top-5 mismatch: {got_top5_ids} vs {ref_top5_ids}"
            lmh_err = float(np.max(np.abs(got_top5_vals - ref_top5_vals)))
            assert lmh_err <= 1e-4, f"lm_head_cs err={lmh_err} > 1e-4"
            print(
                f"[6/7] Live gfx1151 nc16_lm_head_cs on real output.weight [{out_v_rows}x3072]: "
                f"survivors={ns}/{out_v_rows} (pruned {prune_pct:.2f}%), top-1/top-5=EXACT, err={lmh_err:.3e}",
                flush=True,
            )

            # 7. Live gfx1151 nc16_abliterate (exact 0.0 below tau + <= 1e-4 norm-preserving above tau)
            h_res = rng.normal(0.0, 1.0, size=(1, 3, 3072)).astype(np.float32)
            r_dir = rng.normal(0.0, 1.0, size=(3, 2, 3072)).astype(np.float32)
            r_dir /= np.linalg.norm(r_dir, axis=-1, keepdims=True)
            r_bf16 = ref.f32_to_bf16_u16(r_dir)
            r_pt = torch.from_numpy(r_bf16.copy()).view(torch.bfloat16).float()

            # Exact 0.0 when dot(h, r) <= tau
            run_loom_expect_exact(
                KERNELS_DIR / "nc16_abliterate.loom", "nc16_abliterate", (3, 1, 1),
                ["i32=3072", "i32=2", "i32=1", "i32=1", "f32=0.8", "f32=1000.0"],
                [(f"{h_res.size}xf32", h_res), (f"{r_bf16.size}xbf16", r_bf16)],
                [(f"{h_res.size}xf32", h_res), (f"{r_bf16.size}xbf16", r_bf16)],
            )
            # Triggered projection + norm preservation vs PyTorch
            h_trig = h_res.copy()
            h_trig[0, 0] += 8.0 * r_pt[0, 0].numpy()
            (h_ab_gpu,) = run_loom_outputs(
                KERNELS_DIR / "nc16_abliterate.loom", "nc16_abliterate", (3, 1, 1),
                ["i32=3072", "i32=2", "i32=1", "i32=1", "f32=0.8", "f32=0.5"],
                [(f"{h_trig.size}xf32", h_trig), (f"{r_bf16.size}xbf16", r_bf16)],
                [(0, h_trig.size, np.float32)],
            )
            h_ab_pt = torch.from_numpy(h_trig.copy())
            for s in range(3):
                v = h_ab_pt[0, s].clone()
                n2_orig = float(torch.dot(v, v))
                mod = False
                for rk in range(2):
                    p = float(torch.dot(v, r_pt[s, rk]))
                    if p > 0.5:
                        v = v - 0.8 * (p - 0.5) * r_pt[s, rk]
                        mod = True
                if mod:
                    v = v * float(np.sqrt(n2_orig / float(torch.dot(v, v))))
                h_ab_pt[0, s] = v
            ab_err = float(np.max(np.abs(h_ab_gpu.reshape(1, 3, 3072) - h_ab_pt.numpy())))
            assert ab_err <= 1e-4, f"abliterate err={ab_err} > 1e-4"
            print(f"[7/7] Live gfx1151 nc16_abliterate: pass-through=0.0, triggered err={ab_err:.3e}", flush=True)

            # Verify O_DIRECT io_uring stats
            d_reads, d_bytes, wait_cqe, io_err = (
                ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0)
            )
            ulib.nc16_uring_get_stats(
                uh, ctypes.byref(d_reads), ctypes.byref(d_bytes),
                ctypes.byref(wait_cqe), ctypes.byref(io_err)
            )
            assert d_reads.value > 0 and wait_cqe.value > 0 and io_err.value == 0
            print(
                f"=== E2E REAL-WEIGHT ROUND-TRIP PASSED in {time.monotonic() - t0:.1f}s | "
                f"io_uring O_DIRECT reads={d_reads.value} ({d_bytes.value/1e6:.1f} MB, wait_cqe={wait_cqe.value}, err=0) | "
                f"peak_rss={rss_gib():.2f} GiB ===",
                flush=True,
            )
        finally:
            ulib.nc16_uring_close(uh)

    idx.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
