#!/bin/bash
# 1-workgroup sanitizer gate for the v6 gpu runtime path.
#
# runs EVERY export of every v6 runtime hsaco at exactly 1 workgroup
# (grid 1x1x1) under --sanitizer=all instrumentation, each kernel in its own
# process under `timeout 30`, before the full live tests. the hsacos must be
# the sanitizer=all builds produced by scripts/compile_gate_v6_static.sh.
#
# SAFETY: the default mode is DRY-RUN (prints the exact commands, executes
# nothing). real execution requires BOTH --exec AND --i-own-the-gpu, and
# refuses to start while any other process holds /dev/kfd, /dev/dri/render*
# or /dev/accel/* open (a sibling gpu worker may own the device).
#
# usage:
#   bash tests/run_v6_sanitizer_gate.sh                     # dry-run (default)
#   bash tests/run_v6_sanitizer_gate.sh --exec --i-own-the-gpu            # gate only
#   bash tests/run_v6_sanitizer_gate.sh --exec --i-own-the-gpu --full    # gate + full tests
set -u
WT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PY=${PY:-/home/q/Downloads/bin/python3}
DRIVER=$WT/tests/run_v6_sanitizer_1wg.py
# #1046: sanitizer=all builds live ONLY in /tmp/san/v6_static_gate, written by
# the fixed scripts/compile_gate_v6_static.sh. NEVER fall back to the
# production runtime/build/kernels dir: those are uninstrumented deploy builds
# and gating against them passes vacuously (no asan instrumentation to trip).
HSACO_DIR=${HSACO_DIR:-/tmp/san/v6_static_gate}
if [ ! -d "$HSACO_DIR" ]; then
  echo "MISSING sanitizer hsaco dir: $HSACO_DIR (run scripts/compile_gate_v6_static.sh first)"
  exit 2
fi
TIMEOUT_S=${TIMEOUT_S:-30}
# --sanitizer=all images declare the `iree_asan_config` + `iree_tsan_config`
# runtime service globals; the device must provision them or every load fails
# with "GPU image requires runtime service global ..., which the native device
# has not provisioned". NC16_HAL_ASAN=1 requests both at device creation.
NC16_HAL_ASAN=${NC16_HAL_ASAN:-1}
export NC16_HAL_ASAN

# v6 runtime path hsacos (sanitizer=all builds from scripts/compile_gate_v6_static.sh)
HSACOS=(
  nc16_sfc_bf16        # codec 5  BF16-SHK2-4W gemv/decode
  nc16_dense_w2_zskip  # codec 10 DWZ-48 w2 zskip + k1 ksplit combine
  nc16_k1_dense        # k1 dense kernels incl. ksplit combine
  nc16_k1_moe_mix      # k1 e8m0_v5 batch + gpu_route_top10 (v6 verify-K w1/w2 path)
  nc16_sfc_mxfp4       # HUF_PAIR expert w1 / w2_rm / w2_zskip + k1 batch w1/w2
  nc16_tans_v5         # E8M0_SC8 scale decode (v5 tables)
  nc16_penumbra_lmhead # .penumbra sidecar lm_head kernels
)

EXEC=0
OWN=0
FULL=0
for a in "$@"; do
  case "$a" in
    --exec) EXEC=1 ;;
    --i-own-the-gpu) OWN=1 ;;
    --full) FULL=1 ;;
    *) echo "unknown arg: $a"; exit 2 ;;
  esac
done

# ---- collect the per-kernel command list (cpu-only: driver --list parses .loom) ----
CMDS=()
for h in "${HSACOS[@]}"; do
  hsaco=$HSACO_DIR/$h.hsaco
  if [ ! -f "$hsaco" ]; then
    echo "MISSING hsaco: $hsaco (run scripts/compile_gate_v6_static.sh first)"
    exit 2
  fi
  while IFS= read -r k; do
    [ -z "$k" ] && continue
    CMDS+=("timeout $TIMEOUT_S $PY $DRIVER --hsaco $hsaco --kernel $k")
  done < <("$PY" "$DRIVER" --hsaco "$hsaco" --list)
done

echo "=== v6 1-wg sanitizer gate: ${#CMDS[@]} kernels across ${#HSACOS[@]} hsacos ==="
echo "hsaco dir: $HSACO_DIR (must be sanitizer=all builds; gate log: results/loom_compile_gate_v6_static.tsv)"

if [ "$EXEC" -eq 0 ]; then
  echo "DRY-RUN: nothing executed. would run:"
  for c in "${CMDS[@]}"; do echo "  $c"; done
  if [ "$FULL" -eq 1 ]; then
    echo "  $PY $WT/tests/test_v6_gpu_dense.py   (only after every 1-wg kernel passes)"
    [ -f "$WT/tests/test_v6_gpu_moe.py" ] && echo "  $PY $WT/tests/test_v6_gpu_moe.py"
  fi
  echo "to execute: bash tests/run_v6_sanitizer_gate.sh --exec --i-own-the-gpu [--full]"
  exit 0
fi

if [ "$OWN" -eq 0 ]; then
  echo "REFUSING: --exec requires --i-own-the-gpu (confirm the gpu is exclusively yours)"
  exit 2
fi

# ---- busy check: refuse while another process holds kfd/render/accel ----
busy=$(for p in /proc/[0-9]*; do
  [ "$p" = "/proc/$$" ] && continue
  for fd in "$p"/fd/*; do
    t=$(readlink "$fd" 2>/dev/null)
    case "$t" in
      /dev/kfd|/dev/dri/render*|/dev/accel/*) echo "$p $fd -> $t" ;;
    esac
  done
done 2>/dev/null)
if [ -n "$busy" ]; then
  echo "REFUSING: gpu device nodes are held by other processes:"
  echo "$busy"
  exit 2
fi

fail=0
n=0
for c in "${CMDS[@]}"; do
  n=$((n + 1))
  echo "--- [$n/${#CMDS[@]}] $c"
  if ! eval "$c"; then
    echo "GATE FAIL at command: $c"
    fail=1
    break
  fi
done

if [ "$fail" -eq 0 ]; then
  echo "=== 1-wg sanitizer gate: ALL ${#CMDS[@]} KERNELS CLEAN ==="
  if [ "$FULL" -eq 1 ]; then
    echo "=== running full live tests ==="
    "$PY" "$WT/tests/test_v6_gpu_dense.py" || fail=1
    if [ -f "$WT/tests/test_v6_gpu_moe.py" ]; then
      "$PY" "$WT/tests/test_v6_gpu_moe.py" || fail=1
    else
      echo "note: tests/test_v6_gpu_moe.py not present, skipped"
    fi
  fi
else
  echo "=== 1-wg sanitizer gate: FAILURES PRESENT (full tests NOT run) ==="
fi
exit $fail
