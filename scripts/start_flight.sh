#!/usr/bin/env bash
# NemoChonk-16G Flight Unified Launcher (v7.nc16 + XDNA2 tlwu + PEARL + OmniSuffix + DynK)
# Stock 80W / DPM=auto / NPU turbo (zero clock caps, zero busy-spin).
# Strict FD isolation: GPU server = /dev/kfd only; NPU tlwu daemon / prefill = /dev/accel/accel0 only.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${NC16_PYTHON:-/home/q/Development/Scratch/loom-0.3/venv/bin/python3}"
NC16_PATH="${NC16_PATH:-$REPO_ROOT/models/nemochonk-nano-95b-mxfp4-v7.nc16}"
TLWU_BIN="${NC16_TLWU_BIN:-$REPO_ROOT/models/dflash2-tlwu/dflash2_tlwu_q3.bin}"
HOST="${NC16_HOST:-127.0.0.1}"
PORT="${NC16_PORT:-8088}"
MODEL_ID="${NC16_MODEL_ID:-m5-nano-local}"
CACHE_GIB="${NC16_EXPERT_CACHE_GIB:-9.2}"

# Architectural low-W efficiency (zero busy-wait spinloops, stock 80W + DPM=auto)
export NC16_HAL_SPIN_US=0
export NC16_READY_FIRST_MOE=1
export NC16_URING_MULTI_ISSUER=1
export NC16_V7_WIDE=1
export NC16_TAP_CAPTURE=1
export NC16_GPU_VK_PREFILL="${NC16_GPU_VK_PREFILL:-1}"
# Fast FD-isolated pure-NPU prefill (#1085; /dev/accel/accel0 in isolated child, kfd=0)
# and live XDNA2 tlwu drafter daemon (cleanly serialized around NPU prefill):
export NC16_NPU_CHILD_PACK_FN="${NC16_NPU_CHILD_PACK_FN:-engine.npu_prefill_child:pack_v7_npu_prefill}"
export NC16_NPU_PREFILL_MIN_TOKENS="${NC16_NPU_PREFILL_MIN_TOKENS:-256}"
export NC16_TLWU_LIVE="${NC16_TLWU_LIVE:-1}"
export OMP_NUM_THREADS=1

CHILD_PID=""
cleanup() {
  local rc=$?
  trap - INT TERM EXIT
  if [ -n "$CHILD_PID" ] && kill -0 "$CHILD_PID" 2>/dev/null; then
    kill -TERM "$CHILD_PID" 2>/dev/null || true
    for _ in $(seq 1 40); do
      kill -0 "$CHILD_PID" 2>/dev/null || break
      sleep 0.1
    done
    if kill -0 "$CHILD_PID" 2>/dev/null; then
      kill -KILL "$CHILD_PID" 2>/dev/null || true
    fi
    wait "$CHILD_PID" 2>/dev/null || true
  fi
  # Reap any stray tlwu daemon spawned under our process group
  pkill -TERM -P $$ 2>/dev/null || true
  exit "$rc"
}
trap cleanup INT TERM EXIT

EXTRA_ARGS=()
# #1018 Crystal-Ball head: explicit NC16_CRYSTALBALL_BIN wins; otherwise auto-detect the
# turnkey export at models/crystalball_r256_int8.bin (produced by run_1018_crystalball.sh).
CB_BIN="${NC16_CRYSTALBALL_BIN:-}"
if [ -z "$CB_BIN" ] && [ -f "$REPO_ROOT/models/crystalball_r256_int8.bin" ]; then
  CB_BIN="$REPO_ROOT/models/crystalball_r256_int8.bin"
  echo "[start_flight] auto-detected crystalball bin: $CB_BIN"
fi
if [ -n "$CB_BIN" ] && [ -f "$CB_BIN" ]; then
  EXTRA_ARGS+=(--crystalball-bin "$CB_BIN")
fi
DEFAULT_NCAB_V2_BIN="$REPO_ROOT/models/ncab_v2.bin"
if [ -z "${NC16_NCAB_V2_BIN+x}" ] && [ -f "$DEFAULT_NCAB_V2_BIN" ]; then
  NC16_NCAB_V2_BIN="$DEFAULT_NCAB_V2_BIN"
fi
if [ -n "${NC16_NCAB_V2_BIN:-}" ] && [ "${NC16_NCAB_V2_BIN}" != "off" ] && [ -f "${NC16_NCAB_V2_BIN}" ]; then
  EXTRA_ARGS+=(--ncab-v2-bin "$NC16_NCAB_V2_BIN")
fi
if [ "${NC16_NO_ABLITERATE:-0}" = "1" ]; then
  EXTRA_ARGS+=(--no-abliterate)
fi

cd "$REPO_ROOT"
"$PY" -m serve \
  --nc16 "$NC16_PATH" \
  --host "$HOST" \
  --port "$PORT" \
  --model-id "$MODEL_ID" \
  --prefill-backend npu \
  --drafter tlwu \
  --drafter-bin "$TLWU_BIN" \
  --suffix-max-draft 12 \
  --expert-cache-gib "$CACHE_GIB" \
  --device "rdna://0?completion_spin_ns=0" \
  "${EXTRA_ARGS[@]}" \
  "$@" &
CHILD_PID=$!
wait "$CHILD_PID"
