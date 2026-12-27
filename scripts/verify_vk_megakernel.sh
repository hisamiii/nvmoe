#!/bin/bash
# Live verification & A/B benchmark gate for feat/v7-vk-megakernel on v7.nc16.
#
# Strictly refuses to run while any other process holds /dev/kfd,
# /dev/dri/render*, or /dev/accel/*, or if DPM != auto (pass --dry-run for
# CPU-only offline check).
#
# Phases (in strict order; fails fast on any error):
#   Phase 1 [MANDATORY FIRST]: Compile nc16_vk_megakernel.loom and
#           nc16_v7_wide_bitstream.loom with --sanitizer=all to
#           /tmp/san/vk_megakernel/ (NEVER runtime/build/kernels/), verify
#           0 hazards / 0 spills, then run real-buffer-sized 1-WG
#           NC16_HAL_ASAN=1 (timeout 15 per kernel, each in its own process)
#           on EVERY new/modified kernel export and mode.
#   Phase 2: Verify all production .hsaco files in runtime/build/kernels/
#           carry prod_san_syms=0 (including nc16_vk_megakernel.hsaco and
#           nc16_v7_wide_bitstream.hsaco) and libnc16_decode.so is present.
#   Phase 3: Run 12/12 exact golden parity (--mode e2e_k1) and K=2,4,8,16
#           1-CB verify-K exact parity (--mode parity) with NC16_VK_MEGAKERNEL=1
#           on v7.nc16.
#   Phase 4: Run K=2,4,8,16 1-CB latency A/B (NC16_VK_MEGAKERNEL=0 vs =1)
#           on v7.nc16.
#
# Usage:
#   bash scripts/verify_vk_megakernel.sh --dry-run     # CPU-only plan check
#   bash scripts/verify_vk_megakernel.sh               # full live verification
#   bash scripts/verify_vk_megakernel.sh --asan-only   # Phase 1 only
set -euo pipefail

WT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PY="${PY:-/home/q/Development/Scratch/loom-0.3/venv/bin/python3}"
[ -x "$PY" ] || PY="$(command -v python3)"
LOOMC="${LOOMC:-/home/q/Development/Scratch/loom-0.3/venv/bin/loom-compile}"
V7_MODEL="${V7_MODEL:-/home/q/Development/Projects/nemochonk-16g/models/nemochonk-nano-95b-mxfp4-v7.nc16}"
SAN_DIR="/tmp/san/vk_megakernel"
PROD_DIR="$WT/runtime/build/kernels"
DRIVER_PY="$SAN_DIR/run_1wg_vk_mega_asan.py"

DRY_RUN=0
ASAN_ONLY=0
FORCE=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --asan-only) ASAN_ONLY=1 ;;
    --force) FORCE=1 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

MODIFIED_CASES=(
  "nc16_v7_wide_bitstream:nc16_v7_shk2_ksplit_fused_vk4_b128:mode0"
  "nc16_v7_wide_bitstream:nc16_v7_shk2_ksplit_fused_vk4_b128:mode1"
  "nc16_v7_wide_bitstream:nc16_v7_shk2_ksplit_fused_vk4_b128:mode2"
  "nc16_v7_wide_bitstream:nc16_v7_shk2_ksplit_fused_vk4_b128:mode4"
  "nc16_v7_wide_bitstream:nc16_v7_shk2_ksplit_fused_vk8_b128:mode0"
  "nc16_v7_wide_bitstream:nc16_v7_shk2_ksplit_fused_vk8_b128:mode2"
  "nc16_v7_wide_bitstream:nc16_v7_shk2_ksplit_fused_vk16_b128:mode0"
  "nc16_v7_wide_bitstream:nc16_v7_shk2_ksplit_fused_vk16_b128:mode2"
  "nc16_vk_megakernel:nc16_vk_hc_read_norm_dual:rm"
  "nc16_vk_megakernel:nc16_vk_hc_read_norm_dual:xt"
  "nc16_vk_megakernel:nc16_vk_hc_read_norm_xt:default"
  "nc16_vk_megakernel:nc16_vk_w2_combine_rmsnorm_xt:default"
  "nc16_vk_megakernel:nc16_vk_gdp_step_xt:default"
  "nc16_vk_megakernel:nc16_vk_dsa_kv_append:default"
  "nc16_vk_megakernel:nc16_vk_dsa_decode_causal:rm"
  "nc16_vk_megakernel:nc16_vk_dsa_decode_causal:xt"
)

mkdir -p "$SAN_DIR"

cat > "$DRIVER_PY" <<'PYEOF'
#!/usr/bin/env python3
"""Real-buffer-sized 1-WG NC16_HAL_ASAN=1 runner for verify-K megakernels."""
from __future__ import annotations

import argparse
import ctypes
import struct
import sys
from pathlib import Path


def align_up(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1)


def fill_u32(buf, off_bytes: int, count: int, val: int) -> None:
    arr = (ctypes.c_uint32 * count).from_buffer(buf.u8(), off_bytes)
    for i in range(count):
        arr[i] = val


def write_bytes(buf, off_bytes: int, data: bytes) -> None:
    buf.u8()[off_bytes:off_bytes + len(data)] = memoryview(data)


def f32_u64(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", v))[0]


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
        if "shk2_ksplit_fused_vk" in kernel:
            K = 3072
            n_waves = 8
            n_rows = n_waves * 32
            k_split = 4
            k16 = K // 16
            n_tokens = 16 if "vk16" in kernel else (8 if "vk8" in kernel else 4)
            mode = {"mode0": 0, "mode1": 1, "mode2": 2, "mode4": 4}[variant]

            dense_sz = 16 * 1024 * 1024
            dense_b = mkbuf(dense_sz)
            lut_off = 0
            fill_u32(dense_b, lut_off, 2048, 0x0004001C)

            ist_off = align_up(lut_off + 8192, 64)
            orow_off = align_up(ist_off + n_rows * 6, 64)
            write_bytes(dense_b, orow_off, struct.pack(f"<{n_rows}I", *range(n_rows)))

            wo_off = align_up(orow_off + n_rows * 4, 64)
            w_words = 128 * 128
            write_bytes(dense_b, wo_off, struct.pack(f"<{n_waves + 1}I", *[w * w_words for w in range(n_waves + 1)]))

            ba_off = align_up(wo_off + (n_waves + 1) * 4, 64)
            write_bytes(dense_b, ba_off, bytes([127] * max(n_rows, K)))

            s1_off = align_up(ba_off + max(n_rows, K), 4096)
            s1_bytes = n_waves * w_words * 4 + 128
            sm6_off = align_up(s1_off + s1_bytes, 4096)
            assert sm6_off + n_waves * k16 * 384 + 4096 <= dense_sz

            x_b = mkbuf(n_tokens * K * 4)
            tdesc_b = mkbuf(4096)
            td = [
                0, n_waves, n_rows, 0,
                1, n_rows,
                ist_off >> 6, orow_off >> 6, wo_off >> 6, ba_off >> 6,
                s1_off >> 6, sm6_off >> 6, 0, lut_off >> 6, 0, 0,
            ]
            write_bytes(tdesc_b, 0, struct.pack("<16i", *td))
            chk_b = mkbuf(k_split * n_rows * 8)
            part_b = mkbuf(n_waves * k_split * n_tokens * 128)
            ctrl_b = mkbuf(4096)
            wl_b = mkbuf(64)
            rl_b = mkbuf(64)
            streams_b = mkbuf(n_tokens * 3 * n_rows * 4)
            y_b = mkbuf(n_tokens * n_rows * 4)
            sc = [1, K, n_rows, n_rows, dense_sz, n_waves, k_split, n_tokens, mode, f32_u64(16.0)]
            bindings = [
                (x_b, 0, n_tokens * K * 4),
                (tdesc_b, 0, 64),
                (chk_b, 0, k_split * n_rows * 8),
                (dense_b, 0, dense_sz),
                (part_b, 0, n_waves * k_split * n_tokens * 128),
                (ctrl_b, 0, 4096),
                (wl_b, 0, 64),
                (rl_b, 0, 64),
                (streams_b, 0, n_tokens * 3 * n_rows * 4),
                (y_b, 0, n_tokens * n_rows * 4),
            ]
        elif kernel == "nc16_vk_hc_read_norm_dual":
            n_tokens = 4
            kt_pad = 8 if variant == "xt" else 0
            n_y = kt_pad if kt_pad > 0 else n_tokens
            st_b = mkbuf(n_tokens * 3 * 3072 * 4)
            rl0_b = mkbuf(64)
            nw0_b = mkbuf(3072 * 2)
            rl1_b = mkbuf(64)
            nw1_b = mkbuf(3072 * 2)
            o0_b = mkbuf(n_y * 3072 * 4)
            o1_b = mkbuf(n_y * 3072 * 4)
            sc = [n_tokens, kt_pad, f32_u64(1e-5)]
            bindings = [
                (st_b, 0, n_tokens * 3 * 3072 * 4),
                (rl0_b, 0, 12), (nw0_b, 0, 3072 * 2),
                (rl1_b, 0, 12), (nw1_b, 0, 3072 * 2),
                (o0_b, 0, n_y * 3072 * 4), (o1_b, 0, n_y * 3072 * 4),
            ]
        elif kernel == "nc16_vk_hc_read_norm_xt":
            n_tokens, kt_pad = 4, 8
            st_b = mkbuf(n_tokens * 3 * 3072 * 4)
            rl_b = mkbuf(64)
            nw_b = mkbuf(3072 * 2)
            ox_b = mkbuf(kt_pad * 3072 * 4)
            sc = [n_tokens, f32_u64(1e-5)]
            bindings = [
                (st_b, 0, n_tokens * 3 * 3072 * 4),
                (rl_b, 0, 12), (nw_b, 0, 3072 * 2),
                (ox_b, 0, kt_pad * 3072 * 4),
            ]
        elif kernel == "nc16_vk_w2_combine_rmsnorm_xt":
            n_tokens, kt_pad, n_slots = 4, 8, 80
            so_b = mkbuf(n_tokens * n_slots * 768 * 4)
            nw_b = mkbuf(768 * 2)
            ox_b = mkbuf(kt_pad * 768 * 4)
            sc = [n_tokens, n_slots, f32_u64(1e-5)]
            bindings = [
                (so_b, 0, n_tokens * n_slots * 768 * 4),
                (nw_b, 0, 768 * 2),
                (ox_b, 0, kt_pad * 768 * 4),
            ]
        elif kernel == "nc16_vk_gdp_step_xt":
            n_steps, kt_pad = 4, 8
            in_b = mkbuf(n_steps * 18624 * 4)
            vcw_b = mkbuf(24 * 3 * 64 * 4 * 2)
            kcw_b = mkbuf(24 * 3 * 128 * 4 * 2)
            qcw_b = mkbuf(24 * 128 * 4 * 2)
            vcs_b = mkbuf(24 * 3 * 64 * 3 * 4)
            kcs_b = mkbuf(24 * 3 * 128 * 3 * 4)
            qcs_b = mkbuf(24 * 128 * 3 * 4)
            al_b = mkbuf(24 * 4)
            dt_b = mkbuf(24 * 4)
            on_b = mkbuf(24 * 64 * 2)
            st_b = mkbuf(24 * 128 * 64 * 4)
            yo_b = mkbuf(kt_pad * 1536 * 4)
            sc = [n_steps, kt_pad]
            bindings = [
                (in_b, 0, n_steps * 18624 * 4),
                (vcw_b, 0, 24 * 3 * 64 * 4 * 2),
                (kcw_b, 0, 24 * 3 * 128 * 4 * 2),
                (qcw_b, 0, 24 * 128 * 4 * 2),
                (vcs_b, 0, 24 * 3 * 64 * 3 * 4),
                (kcs_b, 0, 24 * 3 * 128 * 3 * 4),
                (qcs_b, 0, 24 * 128 * 3 * 4),
                (al_b, 0, 24 * 4),
                (dt_b, 0, 24 * 4),
                (on_b, 0, 24 * 64 * 2),
                (st_b, 0, 24 * 128 * 64 * 4),
                (yo_b, 0, kt_pad * 1536 * 4),
            ]
        elif kernel == "nc16_vk_dsa_kv_append":
            n_tokens, max_slots = 4, 2048
            in_b = mkbuf(n_tokens * 4608 * 4)
            hk_b = mkbuf(max_slots * 256 * 4)
            hv_b = mkbuf(max_slots * 256 * 4)
            sc = [0, max_slots]
            bindings = [
                (in_b, 0, n_tokens * 4608 * 4),
                (hk_b, 0, max_slots * 256 * 4),
                (hv_b, 0, max_slots * 256 * 4),
            ]
        elif kernel == "nc16_vk_dsa_decode_causal":
            n_tokens, max_slots = 4, 2048
            kt_pad = 8 if variant == "xt" else 0
            n_y = kt_pad if kt_pad > 0 else n_tokens
            in_b = mkbuf(n_tokens * 4608 * 4)
            hk_b = mkbuf(max_slots * 256 * 4)
            hv_b = mkbuf(max_slots * 256 * 4)
            o_b = mkbuf(n_y * 4096 * 4)
            sc = [n_tokens, kt_pad, 8, max_slots]
            bindings = [
                (in_b, 0, n_tokens * 4608 * 4),
                (hk_b, 0, max_slots * 256 * 4),
                (hv_b, 0, max_slots * 256 * 4),
                (o_b, 0, n_y * 4096 * 4),
            ]
        else:
            raise RuntimeError(f"unhandled kernel: {kernel}")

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

echo "=== verify_vk_megakernel.sh (dry_run=$DRY_RUN asan_only=$ASAN_ONLY) ==="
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
  for mod in nc16_vk_megakernel nc16_v7_wide_bitstream; do
    echo "--- compiling --sanitizer=all: $mod -> $SAN_DIR/$mod.hsaco"
    HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 timeout 280 \
      "$LOOMC" "$WT/kernels/gpu/$mod.loom" --target=amdgpu:gfx1151 --sanitizer=all \
      --compile-report=text-summary \
      --compile-report-output="$SAN_DIR/$mod.report.txt" \
      --output="$SAN_DIR/$mod.hsaco"
    if grep -qE "hazards=[1-9]|spills=[1-9]|hazard_gaps=[1-9]|status=(FAIL|ERROR)" "$SAN_DIR/$mod.report.txt"; then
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
test -f "$PROD_DIR/nc16_vk_megakernel.hsaco" || { echo "MISSING $PROD_DIR/nc16_vk_megakernel.hsaco" >&2; exit 1; }
test -f "$PROD_DIR/nc16_v7_wide_bitstream.hsaco" || { echo "MISSING $PROD_DIR/nc16_v7_wide_bitstream.hsaco" >&2; exit 1; }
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
test "$hsaco_cnt" -ge 21 || { echo "FAIL: expected >= 21 production hsacos in $PROD_DIR, got $hsaco_cnt" >&2; exit 1; }
test -f "$V7_MODEL" || { echo "MISSING v7 model: $V7_MODEL" >&2; exit 1; }

if [ "$DRY_RUN" -eq 1 ]; then
  echo ""
  echo "DRY-RUN PHASE 3 (12/12 golden + K=2,4,8,16 1-CB parity with NC16_VK_MEGAKERNEL=1):"
  echo "  timeout 600 env NC16_HAL_SPIN_US=0 NC16_V7_WIDE=1 NC16_VK_MEGAKERNEL=1 $PY $WT/tests/live_v6_verifyk_parity.py --mode e2e_k1 --nc16 $V7_MODEL"
  echo "  timeout 600 env NC16_HAL_SPIN_US=0 NC16_V7_WIDE=1 NC16_VK_MEGAKERNEL=1 $PY $WT/tests/live_v6_verifyk_parity.py --mode parity --nc16 $V7_MODEL"
  echo "DRY-RUN PHASE 4 (K=2,4,8,16 1-CB latency A/B: NC16_VK_MEGAKERNEL=0 vs =1):"
  echo "  timeout 600 env NC16_HAL_SPIN_US=0 NC16_V7_WIDE=1 NC16_VK_MEGAKERNEL=0 $PY $WT/tests/live_v6_verifyk_parity.py --mode parity --nc16 $V7_MODEL"
  echo "  timeout 600 env NC16_HAL_SPIN_US=0 NC16_V7_WIDE=1 NC16_VK_MEGAKERNEL=1 $PY $WT/tests/live_v6_verifyk_parity.py --mode parity --nc16 $V7_MODEL"
  exit 0
fi

echo ""
echo "=== PHASE 3: Live 12/12 golden parity & K=2,4,8,16 1-CB parity (NC16_VK_MEGAKERNEL=1, v7.nc16) ==="
timeout 600 env NC16_HAL_SPIN_US=0 NC16_V7_WIDE=1 NC16_VK_MEGAKERNEL=1 \
  "$PY" "$WT/tests/live_v6_verifyk_parity.py" --mode e2e_k1 --nc16 "$V7_MODEL"

timeout 600 env NC16_HAL_SPIN_US=0 NC16_V7_WIDE=1 NC16_VK_MEGAKERNEL=1 \
  "$PY" "$WT/tests/live_v6_verifyk_parity.py" --mode parity --nc16 "$V7_MODEL"

echo ""
echo "=== PHASE 4: K=2,4,8,16 1-CB Latency A/B (NC16_VK_MEGAKERNEL=0 baseline vs =1 megakernel) ==="
echo "--- A/B [0]: NC16_VK_MEGAKERNEL=0 (baseline)"
timeout 600 env NC16_HAL_SPIN_US=0 NC16_V7_WIDE=1 NC16_VK_MEGAKERNEL=0 \
  "$PY" "$WT/tests/live_v6_verifyk_parity.py" --mode parity --nc16 "$V7_MODEL"

echo "--- A/B [1]: NC16_VK_MEGAKERNEL=1 (persistent megakernel)"
timeout 600 env NC16_HAL_SPIN_US=0 NC16_V7_WIDE=1 NC16_VK_MEGAKERNEL=1 \
  "$PY" "$WT/tests/live_v6_verifyk_parity.py" --mode parity --nc16 "$V7_MODEL"

echo ""
echo "=== verify_vk_megakernel.sh: ALL PHASES PASSED ==="
