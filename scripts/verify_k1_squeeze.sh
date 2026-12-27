#!/bin/bash
# Live verification & benchmark gate for feat/v7-gpu-k1-squeeze on v7.nc16.
#
# Run AFTER #1085 frees /dev/kfd (strictly refuses to run while any other
# process holds /dev/kfd, /dev/dri/render*, or /dev/accel/*, or if DPM != auto).
#
# Phases (in strict order; fails fast on any error):
#   Phase 1 [MANDATORY FIRST]: Compile modified .loom files with --sanitizer=all
#           to /tmp/san/k1_squeeze/ (NEVER runtime/build/kernels/), then run
#           real-buffer-sized 1-WG NC16_HAL_ASAN=1 (timeout 15 per kernel, each
#           in its own process) on EVERY modified kernel export.
#   Phase 2: Verify all 20 production .hsaco files in runtime/build/kernels/
#           carry prod_san_syms=0 and libnc16_decode.so is present.
#   Phase 3: Run 12/12 exact golden parity (--mode e2e_k1) and K=1..16 verify-K
#           parity + live K=4,8,16 timing (--mode parity) on v7.nc16.
#   Phase 4: Run warm K=1 1-CB live timing + NC16_HAL_PROFILE=1 breakdown on
#           v7.nc16 (and optional --ab sweep for PERS_WG / KS / W2 variants).
#
# Usage:
#   bash scripts/verify_k1_squeeze.sh --dry-run        # CPU-only plan check
#   bash scripts/verify_k1_squeeze.sh                  # full live verification
#   bash scripts/verify_k1_squeeze.sh --asan-only      # Phase 1 only
#   bash scripts/verify_k1_squeeze.sh --ab             # full + A/B env sweep
set -euo pipefail

WT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PY="${PY:-/home/q/Development/Scratch/loom-0.3/venv/bin/python3}"
[ -x "$PY" ] || PY="$(command -v python3)"
LOOMC="${LOOMC:-/home/q/Development/Scratch/loom-0.3/venv/bin/loom-compile}"
V7_MODEL="${V7_MODEL:-/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v7.nc16}"
SAN_DIR="/tmp/san/k1_squeeze"
PROD_DIR="$WT/runtime/build/kernels"
DRIVER_PY="$SAN_DIR/run_1wg_real_asan.py"

DRY_RUN=0
ASAN_ONLY=0
RUN_AB=0
FORCE=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --asan-only) ASAN_ONLY=1 ;;
    --ab) RUN_AB=1 ;;
    --force) FORCE=1 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

MODIFIED_CASES=(
  "nc16_v7_wide_bitstream:nc16_v7_shk2_ksplit_fused_b128:mode0"
  "nc16_v7_wide_bitstream:nc16_v7_shk2_ksplit_fused_b128:mode1"
  "nc16_v7_wide_bitstream:nc16_v7_shk2_ksplit_fused_b128:mode2"
  "nc16_v7_wide_bitstream:nc16_v7_shk2_multi_b128:default"
  "nc16_v7_wide_bitstream:nc16_v7_shk2_ksplit_b128:default"
  "nc16_v7_wide_bitstream:nc16_v7_huf_pair_w1_b128:default"
  "nc16_v7_wide_bitstream:nc16_v7_huf_pair_w2_zskip_b128:default"
  "nc16_v7_wide_bitstream:nc16_v7_huf_pair_w2_zskip_g16_b128:default"
  "nc16_v7_wide_bitstream:nc16_v7_shk2_verify_k4_b128:default"
  "nc16_v7_wide_bitstream:nc16_v7_shk2_verify_k8_b128:default"
  "nc16_v7_wide_bitstream:nc16_v7_shk2_verify_k16_b128:default"
  "nc16_v7_wide_bitstream:nc16_v7_shk2_multi_vk4_b128:default"
  "nc16_v7_wide_bitstream:nc16_v7_shk2_multi_vk8_b128:default"
  "nc16_v7_wide_bitstream:nc16_v7_shk2_multi_vk16_b128:default"
  "nc16_v7_wide_bitstream:nc16_v7_shk2_ksplit_vk4_b128:default"
  "nc16_v7_wide_bitstream:nc16_v7_shk2_ksplit_vk8_b128:default"
  "nc16_v7_wide_bitstream:nc16_v7_shk2_ksplit_vk16_b128:default"
  "nc16_v7_wide_bitstream:nc16_v7_huf_pair_w1_vk_b128:default"
  "nc16_k1_moe_mix:nc16_k1_e8m0_v5_batch:w2_xpose"
  "nc16_k1_moe_mix:nc16_k1_e8m0_v5_batch:w1_v7"
)

mkdir -p "$SAN_DIR"

cat > "$DRIVER_PY" <<'PYEOF'
#!/usr/bin/env python3
"""Real-buffer-sized 1-WG NC16_HAL_ASAN=1 runner for one modified v7 kernel.

Allocates real v7.nc16-sized HAL buffers and populates valid SHK2/HUF/E8M0 LUTs
and descriptors so every modified hot path (swizzle, k_split=4 stagger, Half A/B
4x b128 burst, release atomics + 4x glc dlc combine, 8 KiB b32 HUF LUT, 100%-occ
W2_ZSKIP, register-only E8M0 W2 transpose) executes under --sanitizer=all.
"""
from __future__ import annotations

import argparse
import ctypes
import struct
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def align_up(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1)


def fill_u32(buf, off_bytes: int, count: int, val: int) -> None:
    arr = (ctypes.c_uint32 * count).from_buffer(buf.u8(), off_bytes)
    for i in range(count):
        arr[i] = val


def write_bytes(buf, off_bytes: int, data: bytes) -> None:
    buf.u8()[off_bytes:off_bytes + len(data)] = memoryview(data)


def run_case(repo: Path, hsaco: Path, kernel: str, variant: str, dry_run: bool) -> int:
    sys.path.insert(0, str(repo))
    if dry_run:
        print(f"DRY-RUN 1WG ASAN: hsaco={hsaco.name} kernel={kernel} variant={variant} grid=(1,1,1)")
        return 0

    from engine import runtime_bridge as rb

    hal = rb.LoomGpuHal()
    tag = hsaco.stem
    hal.load_hsaco(tag, hsaco)
    kh = hal.lookup_kernel(tag, kernel)
    if not kh:
        raise RuntimeError(f"lookup_kernel failed for {kernel} in {hsaco}")

    allocs = []

    def mkbuf(nbytes: int):
        b = hal.alloc_buffer(align_up(max(nbytes, 4096), 4096), min_alignment=4096)
        b.u8()[:] = 0
        allocs.append(b)
        return b

    try:
        # ------------------------------------------------------------------
        # 1. SHK2 family (multi / ksplit / ksplit_fused / verify_k)
        # ------------------------------------------------------------------
        if "shk2" in kernel:
            # Valid SHK2 LUT entry: nb=4, base=0, shift=32-4=28 -> 0x0004001c
            # Consumes 4 bits/weight = 256 bits (2 b128 recs) per k64 block.
            K = 3072
            n_waves = 8
            n_rows = n_waves * 32  # 256 rows (8 full wave32s -> exercises full 8-way swizzle)
            k_split = 4
            k16 = K // 16  # 192
            n_tokens = 16 if "16" in kernel else (8 if "8" in kernel else (4 if "4" in kernel else 1))

            # Dense buffer layout (all 64B aligned, real-sized 16 MiB container)
            dense_sz = 16 * 1024 * 1024
            dense_b = mkbuf(dense_sz)
            lut_off = 0
            fill_u32(dense_b, lut_off, 2048, 0x0004001C)

            ist_off = align_up(lut_off + 8192, 64)
            # init_st = 0 (all 4 states start at LUT slot 0)
            orow_off = align_up(ist_off + n_rows * 6, 64)
            write_bytes(dense_b, orow_off, struct.pack(f"<{n_rows}I", *range(n_rows)))

            wo_off = align_up(orow_off + n_rows * 4, 64)
            # Each wave has 128 b128 recs = 16384 u32 words (64 KiB/wave)
            w_words = 128 * 128
            write_bytes(dense_b, wo_off, struct.pack(f"<{n_waves + 1}I", *[w * w_words for w in range(n_waves + 1)]))

            ba_off = align_up(wo_off + (n_waves + 1) * 4, 64)
            write_bytes(dense_b, ba_off, bytes([127] * max(n_rows, K)))

            s1_off = align_up(ba_off + max(n_rows, K), 4096)
            s1_words = n_waves * w_words
            s1_bytes = s1_words * 4 + 128  # +128B sentinel

            sm6_off = align_up(s1_off + s1_bytes, 4096)
            sm6_bytes = n_waves * k16 * 384 + 4096
            assert sm6_off + sm6_bytes <= dense_sz

            # Real-sized x, y, chk, partial, ctrl, wl, rl, streams
            x_b = mkbuf(max(n_tokens, 16) * K * 4)
            y_b = mkbuf(max(n_tokens, 16) * 18528 * 4)
            tdesc_b = mkbuf(4096)
            td = [
                0, n_waves, n_rows, 0,
                1, n_rows,
                ist_off >> 6, orow_off >> 6, wo_off >> 6, ba_off >> 6,
                s1_off >> 6, sm6_off >> 6, 0, lut_off >> 6, 0, 0,
            ]
            write_bytes(tdesc_b, 0, struct.pack("<16i", *td))
            chk_b = mkbuf(k_split * 18528 * 8)

            if kernel == "nc16_v7_shk2_ksplit_fused_b128":
                mode = {"mode0": 0, "mode1": 1, "mode2": 2}[variant]
                part_b = mkbuf(580 * k_split * 128)  # real max GDP/MLP partial size
                ctrl_b = mkbuf(1024 * 4)
                wl_b = mkbuf(64)
                rl_b = mkbuf(64)
                streams_b = mkbuf(3 * 3072 * 4)
                sc = [1, K, n_rows, n_rows, dense_sz, n_waves, k_split, mode, 0x41800000]
                bindings = [
                    (x_b, 0, K * 4),
                    (tdesc_b, 0, 64),
                    (chk_b, 0, k_split * n_rows * 8),
                    (dense_b, 0, dense_sz),
                    (part_b, 0, n_waves * k_split * 128),
                    (ctrl_b, 0, 1024 * 4),
                    (wl_b, 0, 64),
                    (rl_b, 0, 64),
                    (streams_b, 0, 3 * n_rows * 4),
                    (y_b, 0, n_rows * 4),
                ]
            elif kernel == "nc16_v7_shk2_multi_b128":
                sc = [1, K, n_rows, n_waves, dense_sz]
                bindings = [
                    (x_b, 0, K * 4),
                    (tdesc_b, 0, 64),
                    (dense_b, 0, dense_sz),
                    (y_b, 0, n_rows * 4),
                ]
            elif kernel == "nc16_v7_shk2_ksplit_b128":
                part_b = mkbuf(k_split * 18528 * 4)
                sc = [1, K, n_rows, n_rows, dense_sz]
                bindings = [
                    (x_b, 0, K * 4),
                    (tdesc_b, 0, 64),
                    (chk_b, 0, k_split * n_rows * 8),
                    (dense_b, 0, dense_sz),
                    (part_b, 0, k_split * n_rows * 4),
                ]
            elif kernel.startswith("nc16_v7_shk2_verify_k"):
                sc = [n_rows, K, n_tokens, s1_words, 0, 1, n_rows]
                bindings = [
                    (x_b, 0, n_tokens * K * 4),
                    (dense_b, lut_off, 8192),
                    (dense_b, ist_off, n_rows * 6),
                    (dense_b, orow_off, n_rows * 4),
                    (dense_b, wo_off, (n_waves + 1) * 4),
                    (dense_b, ba_off, n_rows),
                    (dense_b, s1_off, s1_bytes),
                    (dense_b, sm6_off, sm6_bytes),
                    (y_b, 0, n_tokens * n_rows * 4),
                ]
            elif kernel.startswith("nc16_v7_shk2_multi_vk"):
                sc = [1, K, n_rows, n_waves, n_tokens, dense_sz]
                bindings = [
                    (x_b, 0, n_tokens * K * 4),
                    (tdesc_b, 0, 64),
                    (dense_b, 0, dense_sz),
                    (y_b, 0, n_tokens * n_rows * 4),
                ]
            elif kernel.startswith("nc16_v7_shk2_ksplit_vk"):
                part_b = mkbuf(n_tokens * k_split * 18528 * 4)
                sc = [1, K, n_rows, n_rows, n_tokens, dense_sz]
                bindings = [
                    (x_b, 0, n_tokens * K * 4),
                    (tdesc_b, 0, 64),
                    (chk_b, 0, k_split * n_rows * 8),
                    (dense_b, 0, dense_sz),
                    (part_b, 0, n_tokens * k_split * n_rows * 4),
                ]
            else:
                raise RuntimeError(f"unhandled shk2 kernel: {kernel}")

        # ------------------------------------------------------------------
        # 2. HUF_PAIR W1 / W1_VK / W2_ZSKIP / W2_ZSKIP_G16
        # ------------------------------------------------------------------
        elif "huf_pair" in kernel:
            # Valid 16-bit HUF LUT entry: clen=2, m0=1, m1=1, nz0=1, tot=4 -> 0x4492
            dense_sz = 4 * 1024 * 1024
            slab_sz = 16 * 1024 * 1024
            dense_b = mkbuf(dense_sz)
            slab_b = mkbuf(slab_sz)
            lut_off = 0
            write_bytes(dense_b, lut_off, struct.pack("<2048H", *([0x4492] * 2048)))

            if kernel in ("nc16_v7_huf_pair_w1_b128", "nc16_v7_huf_pair_w1_vk_b128"):
                n_alive = 4096
                n_waves = 128
                oc_off = 0
                write_bytes(slab_b, oc_off, struct.pack(f"<{n_alive}H", *range(n_alive)))
                wo_off = align_up(oc_off + n_alive * 2, 64)
                # 128 u16s per lane * 32 lanes = 4096 u16s per wave (16 b128 recs > 96 u16s consumed)
                w_u16 = 32 * 128
                write_bytes(slab_b, wo_off, struct.pack(f"<{n_waves + 1}I", *[w * w_u16 for w in range(n_waves + 1)]))
                st_off = align_up(wo_off + (n_waves + 1) * 4, 64)
                slen_u16 = n_waves * w_u16 + 32
                assert st_off + slen_u16 * 2 <= slab_sz

                if kernel == "nc16_v7_huf_pair_w1_b128":
                    max_slots = 10
                    lat_b = mkbuf(768 * 4)
                    desc_b = mkbuf(4096)
                    w1d = [0, n_alive, 127, 1, lut_off >> 6, oc_off >> 6, wo_off >> 6, st_off >> 6, slen_u16, 0, 0, 0]
                    write_bytes(desc_b, 0, struct.pack("<12i", *w1d))
                    w1_sc_b = mkbuf(max_slots * 4096 * 24)
                    h_out_b = mkbuf(max_slots * 4096 * 4)
                    sc = [max_slots, slab_sz]
                    bindings = [
                        (lat_b, 0, 768 * 4),
                        (desc_b, 0, 48),
                        (dense_b, 0, dense_sz),
                        (slab_b, 0, slab_sz),
                        (w1_sc_b, 0, max_slots * 4096 * 24),
                        (h_out_b, 0, max_slots * 4096 * 4),
                    ]
                else:
                    n_tokens = 16
                    n_slots = 10
                    max_u = 16
                    total_sc_grps = max_u * 64
                    lat_b = mkbuf(n_tokens * 768 * 4)
                    utok_b = mkbuf(max_u * n_tokens * 4)
                    uslot_b = mkbuf(max_u * n_tokens * 4)
                    write_bytes(utok_b, 0, struct.pack("<4i", 0, 1, 2, 3))
                    write_bytes(uslot_b, 0, struct.pack("<4i", 0, 1, 2, 3))
                    desc_b = mkbuf(4096)
                    bd = [
                        n_alive, 0, 0, 127, 1, slen_u16,
                        oc_off & 0xFFFFFFFF, oc_off >> 32,
                        wo_off & 0xFFFFFFFF, wo_off >> 32,
                        st_off & 0xFFFFFFFF, st_off >> 32,
                        0, lut_off & 0xFFFFFFFF, lut_off >> 32, 4,
                    ]
                    write_bytes(desc_b, 0, struct.pack("<16i", *bd))
                    w1_sc_b = mkbuf(total_sc_grps * 24 * 64)
                    h_out_b = mkbuf(n_tokens * n_slots * 4096 * 4)
                    sc = [n_tokens, n_slots, max_u, total_sc_grps]
                    bindings = [
                        (lat_b, 0, n_tokens * 768 * 4),
                        (utok_b, 0, max_u * n_tokens * 4),
                        (uslot_b, 0, max_u * n_tokens * 4),
                        (desc_b, 0, 64),
                        (dense_b, 0, dense_sz),
                        (slab_b, 0, slab_sz),
                        (w1_sc_b, 0, total_sc_grps * 24 * 64),
                        (h_out_b, 0, n_tokens * n_slots * 4096 * 4),
                    ]
            else:
                # nc16_v7_huf_pair_w2_zskip_b128 / _g16_b128
                max_slots = 10
                h_in_b = mkbuf(max_slots * 4096 * 4)
                # Populate live activations on cols 0..127 so zskip decodes real pairs!
                write_bytes(h_in_b, 0, struct.pack("<128f", *([1.0] * 128)))
                top_w_b = mkbuf(max_slots * 4)
                write_bytes(top_w_b, 0, struct.pack("<10f", *([0.25] * 10)))

                col_dir_off = 0
                # 64 x u32 grp_base (u16 offsets) + 4096 x u8 col_len (u16s per col)
                col_len = 128  # 128 u16s = 256 B per col -> 64*128 = 8192 u16s per group
                write_bytes(slab_b, col_dir_off, struct.pack("<64I", *[g * 64 * col_len for g in range(64)]))
                write_bytes(slab_b, col_dir_off + 256, bytes([col_len] * 4096))
                st_off = align_up(col_dir_off + 4352, 64)
                slen_u16 = 4096 * col_len + 8
                assert st_off + slen_u16 * 2 <= slab_sz

                desc_b = mkbuf(4096)
                w2d = [0, 127, lut_off >> 6, col_dir_off >> 6, (col_dir_off + 256) >> 6, st_off >> 6, slen_u16, 0, 0, 0, 0, 0]
                write_bytes(desc_b, 0, struct.pack("<12i", *w2d))
                w2_sc_b = mkbuf(max_slots * 768 * 128)
                slot_out_b = mkbuf(max_slots * 16 * 768 * 4)
                sc = [max_slots, slab_sz]
                bindings = [
                    (h_in_b, 0, max_slots * 4096 * 4),
                    (top_w_b, 0, max_slots * 4),
                    (desc_b, 0, 48),
                    (dense_b, 0, dense_sz),
                    (slab_b, 0, slab_sz),
                    (w2_sc_b, 0, max_slots * 768 * 128),
                    (slot_out_b, 0, max_slots * 16 * 768 * 4),
                ]

        # ------------------------------------------------------------------
        # 3. nc16_k1_e8m0_v5_batch (w2_xpose mode=1 + w1_v7 mode=2)
        # ------------------------------------------------------------------
        elif kernel == "nc16_k1_e8m0_v5_batch":
            dense_sz = 4 * 1024 * 1024
            slab_sz = 8 * 1024 * 1024
            ws_out_sz = 20 * 98304  # real 10 slots w1 + 10 slots w2
            dense_b = mkbuf(dense_sz)
            slab_b = mkbuf(slab_sz)
            ws_out_b = mkbuf(ws_out_sz)
            desc_b = mkbuf(4096)

            # Valid E8M0 tANS LUT (512 x u32 for order-1 / 256 x u32 for order-0):
            # sym=120, mk8=3, nb=2, bs=0 -> 0x7800C800
            lut_off = 0
            fill_u32(dense_b, lut_off, 512, 0x7800C800)

            sc_off = 0
            stream_u16 = 32768
            if variant == "w2_xpose":
                # mode=1 fused w2_scales transpose (1536 rows -> 768x128 bytes)
                e = [1536, sc_off >> 6, (sc_off + 64) >> 6, stream_u16, lut_off >> 6, 0, 0, 255, 1, 0]
            else:
                # mode=2 v7 w1_scales wave32 layout (64*24=1536 rows)
                e = [1536, sc_off >> 6, (sc_off + 64) >> 6, stream_u16, lut_off >> 6, 0, 24, 127, 2, 0]
            write_bytes(desc_b, 0, struct.pack("<10i", *e))
            sc = [ws_out_sz, slab_sz]
            bindings = [
                (desc_b, 0, 40),
                (dense_b, 0, dense_sz),
                (slab_b, 0, slab_sz),
                (ws_out_b, 0, ws_out_sz),
            ]
        else:
            raise RuntimeError(f"unknown kernel: {kernel}")

        hal.batch_begin()
        hal.batch_dispatch(int(kh), (1, 1, 1), sc, bindings, barrier_after=True)
        hal.batch_submit_and_wait()
        err = hal.last_error()
        if err:
            print(f"FAIL 1WG ASAN {kernel} [{variant}]: {err[:240]}")
            return 1
        print(f"PASS 1WG ASAN {kernel} [{variant}] grid=(1,1,1)")
        return 0
    finally:
        for b in allocs:
            b.free()
        hal.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--hsaco", required=True)
    ap.add_argument("--kernel", required=True)
    ap.add_argument("--variant", default="default")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    return run_case(Path(args.repo), Path(args.hsaco), args.kernel, args.variant, args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
PYEOF
chmod +x "$DRIVER_PY"

echo "=== verify_k1_squeeze.sh (dry_run=$DRY_RUN asan_only=$ASAN_ONLY ab=$RUN_AB) ==="
echo "wt=$WT"
echo "model=$V7_MODEL"

if [ "$DRY_RUN" -eq 0 ] && [ "$FORCE" -eq 0 ]; then
  busy=$(for p in /proc/[0-9]*; do
    [ "$p" = "/proc/$$" ] && continue
    for fd in "$p"/fd/*; do
      t=$(readlink "$fd" 2>/dev/null || true)
      case "$t" in
        /dev/kfd|/dev/dri/render*|/dev/accel/*) echo "$p $fd -> $t" ;;
      esac
    done
  done 2>/dev/null || true)
  if [ -n "$busy" ]; then
    echo "REFUSING: GPU/NPU device nodes are held by another process (pass --force to override):" >&2
    echo "$busy" >&2
    exit 2
  fi
  for p in /sys/class/drm/card*/device/power_dpm_force_performance_level; do
    [ -r "$p" ] || continue
    dpm=$(cat "$p")
    if [ "$dpm" != "auto" ]; then
      echo "REFUSING: DPM=$dpm on $p (must be 'auto' for honest timing)" >&2
      exit 2
    fi
  done
fi

echo ""
echo "=== PHASE 1 (MANDATORY FIRST): --sanitizer=all compile + real-buffer 1-WG NC16_HAL_ASAN=1 (timeout 15) ==="
if [ "$DRY_RUN" -eq 0 ]; then
  for mod in nc16_v7_wide_bitstream nc16_k1_moe_mix; do
    echo "--- compiling --sanitizer=all: $mod -> $SAN_DIR/$mod.hsaco"
    HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 timeout 280 \
      "$LOOMC" "$WT/kernels/gpu/$mod.loom" --target=amdgpu:gfx1151 --sanitizer=all \
      --compile-report=text-summary \
      --compile-report-output="$SAN_DIR/$mod.report.txt" \
      --output="$SAN_DIR/$mod.hsaco"
    if grep -qE "hazards=[1-9]|spills=[1-9]|status=(FAIL|ERROR)" "$SAN_DIR/$mod.report.txt"; then
      echo "FAIL: sanitizer static gate failed for $mod" >&2
      exit 1
    fi
  done
fi

idx=0
total=${#MODIFIED_CASES[@]}
for spec in "${MODIFIED_CASES[@]}"; do
  idx=$((idx + 1))
  IFS=: read -r mod kern variant <<< "$spec"
  hsaco="$SAN_DIR/$mod.hsaco"
  if [ "$DRY_RUN" -eq 1 ]; then
    HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" \
      "$PY" "$DRIVER_PY" --repo "$WT" --hsaco "$hsaco" --kernel "$kern" --variant "$variant" --dry-run
  else
    echo "--- [$idx/$total] timeout 15 NC16_HAL_ASAN=1 $kern ($variant)"
    timeout 15 env NC16_HAL_ASAN=1 \
      "$PY" "$DRIVER_PY" --repo "$WT" --hsaco "$hsaco" --kernel "$kern" --variant "$variant"
  fi
done
echo "=== PHASE 1 COMPLETE: ALL $total REAL-BUFFER 1-WG ASAN CASES CLEAN ==="

if [ "$ASAN_ONLY" -eq 1 ]; then
  exit 0
fi

echo ""
echo "=== PHASE 2: Production HSACO purity (prod_san_syms=0) & runtime binary check ==="
test -f "$WT/runtime/build/libnc16_decode.so" || { echo "MISSING $WT/runtime/build/libnc16_decode.so" >&2; exit 1; }
hsaco_cnt=0
for h in "$PROD_DIR"/*.hsaco; do
  [ -f "$h" ] || continue
  hsaco_cnt=$((hsaco_cnt + 1))
  san_syms=$(nm "$h" 2>/dev/null | grep -ciE '__asan|__ubsan|__sanitizer|__msan|__tsan' || true)
  if [ "$san_syms" -ne 0 ]; then
    echo "FAIL: production purity violation in $h (san_syms=$san_syms)" >&2
    exit 1
  fi
done
echo "PROD_PURITY PASS: hsacos=$hsaco_cnt prod_san_syms=0"
test "$hsaco_cnt" -ge 20 || { echo "FAIL: expected 20 production hsacos in $PROD_DIR, got $hsaco_cnt" >&2; exit 1; }
test -f "$V7_MODEL" || { echo "MISSING v7 model: $V7_MODEL" >&2; exit 1; }

if [ "$DRY_RUN" -eq 1 ]; then
  echo ""
  echo "DRY-RUN PHASE 3:"
  echo "  timeout 600 env NC16_HAL_SPIN_US=0 NC16_V7_WIDE=1 $PY $WT/tests/live_v6_verifyk_parity.py --mode e2e_k1 --nc16 $V7_MODEL"
  echo "  timeout 600 env NC16_HAL_SPIN_US=0 NC16_V7_WIDE=1 $PY $WT/tests/live_v6_verifyk_parity.py --mode parity --nc16 $V7_MODEL"
  echo "DRY-RUN PHASE 4:"
  echo "  timeout 600 env NC16_HAL_SPIN_US=0 NC16_V7_WIDE=1 $PY $WT/tests/bench_live_v6.py 16 11.0 10 $V7_MODEL"
  echo "  timeout 600 env NC16_HAL_SPIN_US=0 NC16_V7_WIDE=1 NC16_HAL_PROFILE=1 $PY $WT/tests/bench_live_v6.py 8 11.0 6 $V7_MODEL"
  if [ "$RUN_AB" -eq 1 ]; then
    echo "DRY-RUN PHASE 4B (--ab sweep): PERS_WG=160/280/320, GDP_MULTI_KS=4/5, W2_V6=0/1, W2_G16=0/1"
  fi
  exit 0
fi

echo ""
echo "=== PHASE 3: Live 12/12 golden parity & K=1..16 verify-K parity + timing (v7.nc16) ==="
timeout 600 env NC16_HAL_SPIN_US=0 NC16_V7_WIDE=1 \
  "$PY" "$WT/tests/live_v6_verifyk_parity.py" --mode e2e_k1 --nc16 "$V7_MODEL"

timeout 600 env NC16_HAL_SPIN_US=0 NC16_V7_WIDE=1 \
  "$PY" "$WT/tests/live_v6_verifyk_parity.py" --mode parity --nc16 "$V7_MODEL"

echo ""
echo "=== PHASE 4: Warm K=1 1-CB live timing + kernel profile breakdown (v7.nc16) ==="
timeout 600 env NC16_HAL_SPIN_US=0 NC16_V7_WIDE=1 \
  "$PY" "$WT/tests/bench_live_v6.py" 16 11.0 10 "$V7_MODEL"

echo ""
echo "=== PHASE 4A: NC16_HAL_PROFILE=1 per-kernel breakdown (v7.nc16) ==="
timeout 600 env NC16_HAL_SPIN_US=0 NC16_V7_WIDE=1 NC16_HAL_PROFILE=1 \
  "$PY" "$WT/tests/bench_live_v6.py" 8 11.0 6 "$V7_MODEL"

if [ "$RUN_AB" -eq 1 ]; then
  echo ""
  echo "=== PHASE 4B: Targeted A/B sweep (PERS_WG / KS / W2 variants) ==="
  for cfg in \
    "NC16_V7_PERS_WG=160" \
    "NC16_V7_PERS_WG=320" \
    "NC16_V7_GDP_MULTI_KS=5 NC16_V7_MLP_W1_KS=5 NC16_V7_GDP_WO_KS=5 NC16_V7_DSA_MULTI_KS=5 NC16_V7_DSA_WO_KS=5 NC16_V7_SHARED_W1_KS=5" \
    "NC16_V7_W2_V6=1" \
    "NC16_V7_W2_G16=1"; do
    echo "--- A/B config: $cfg"
    timeout 600 env NC16_HAL_SPIN_US=0 NC16_V7_WIDE=1 $cfg \
      "$PY" "$WT/tests/bench_live_v6.py" 12 11.0 8 "$V7_MODEL"
  done
fi

echo ""
echo "=== verify_k1_squeeze.sh: ALL PHASES PASSED ==="
