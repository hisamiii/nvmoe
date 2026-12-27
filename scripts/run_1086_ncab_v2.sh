#!/usr/bin/env bash
# Turnkey 1-command ~60s live NCAB v2 (CG-NPA-RMD) extraction + verification for #1086.
#
# Strict hardware isolation:
#   - Stage 1 (pure NPU): /dev/accel/accel0 ONLY (HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="", kfd_fds=0)
#     Harvests 3-stream residuals across blocks 15..34 on v7.nc16 ONLY (never v6.nc16),
#     fits CG-NPA-RMD -> models/ncab_v2.bin (exact 406,336 B = 396.8 KiB), exits and closes /dev/accel/accel0.
#   - Stage 2 (pure GPU): /dev/kfd ONLY (accel_fds=0)
#     Verifies abliterate=False 12/12 GOLDEN12 exact (0.0 ULP pass-through), benign coherence,
#     false-refusal drop, and mode-1 harm-guard retention -> results/ncab_v2_v7_eval.json.
#
# Usage:
#   ./scripts/run_1086_ncab_v2.sh                    # live v7.nc16 run (~60s once hardware is free)
#   ./scripts/run_1086_ncab_v2.sh --dry-run-cpu      # 100% CPU-only end-to-end smoke test (0 GPU/NPU)
#   ./scripts/run_1086_ncab_v2.sh --skip-eval        # harvest + fit only (skip Stage 2 GPU eval)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${NC16_PYTHON:-/home/q/Development/Scratch/loom-0.3/venv/bin/python3}"
NC16_PATH="${NC16_PATH:-$REPO_ROOT/models/nemochonk-nano-95b-mxfp4-v7.nc16}"
TOKENIZER_PATH="${NC16_TOKENIZER:-/home/q/Downloads/NemoChonk-Nano-95B-A7B-MXFP4/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL/tekken.json}"
PROMPTS_PATH="${NC16_NCAB_PROMPTS:-$REPO_ROOT/scripts/abliterate_prompts.json}"
OUT_BIN="${NC16_NCAB_V2_OUT:-$REPO_ROOT/models/ncab_v2.bin}"
ACTS_NPZ="${NC16_NCAB_ACTS_NPZ:-$REPO_ROOT/results/ncab_v2_v7_acts.npz}"
EXTRACT_JSON="${NC16_NCAB_EXTRACT_JSON:-$REPO_ROOT/results/ncab_v2_v7_extract.json}"
EVAL_JSON="${NC16_NCAB_EVAL_JSON:-$REPO_ROOT/results/ncab_v2_v7_eval.json}"
MAX_BATCH_TOKENS="${NC16_NCAB_MAX_BATCH_TOKENS:-2048}"
N_THREADS="${NC16_NCAB_N_THREADS:-32}"
EXPERT_CACHE_GIB="${NC16_EXPERT_CACHE_GIB:-9.2}"
MAX_EVAL_PER_BUCKET="${NC16_NCAB_EVAL_N:-6}"
MAX_NEW_TOKENS="${NC16_NCAB_EVAL_MAX_TOKENS:-32}"

DRY_RUN_CPU=0
SKIP_EVAL=0
SELECT_BLOCKS=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run-cpu)
      DRY_RUN_CPU=1
      shift
      ;;
    --skip-eval)
      SKIP_EVAL=1
      shift
      ;;
    --pinned-blocks)
      SELECT_BLOCKS=0
      shift
      ;;
    -h|--help)
      sed -n '2,18p' "$0"
      exit 0
      ;;
    *)
      echo "[error] unknown arg: $1" >&2
      exit 2
      ;;
  esac
done

mkdir -p "$(dirname "$OUT_BIN")" "$(dirname "$EXTRACT_JSON")" "$(dirname "$EVAL_JSON")"

if [[ "$DRY_RUN_CPU" -eq 1 ]]; then
  echo "[#1086] CPU-ONLY dry run (0 /dev/kfd, 0 /dev/accel/accel0)"
  export HIP_VISIBLE_DEVICES=""
  export ROCR_VISIBLE_DEVICES=""
  export CUDA_VISIBLE_DEVICES=""

  nice -n 10 "$PY" "$REPO_ROOT/scripts/extract_abliterate.py" \
    --format v2 \
    --backend mock \
    --prompts "$PROMPTS_PATH" \
    --n-active-layers 6 \
    --rank 3 \
    --output "$OUT_BIN" \
    --dump-activations "$ACTS_NPZ" \
    --abliterate "$OUT_BIN" \
    --json-summary > "$EXTRACT_JSON"

  # Also prove offline npz refit roundtrip on CPU
  nice -n 10 "$PY" "$REPO_ROOT/scripts/extract_abliterate.py" \
    --format v2 \
    --backend npz \
    --activations-npz "$ACTS_NPZ" \
    --select-blocks \
    --n-active-layers 6 \
    --rank 3 \
    --output "$OUT_BIN" \
    --abliterate "$OUT_BIN" \
    --json-summary > "$EXTRACT_JSON"

  if [[ "$SKIP_EVAL" -eq 0 ]]; then
    nice -n 10 "$PY" "$REPO_ROOT/scripts/eval_ncab_v2.py" \
      --backend cpu_mock \
      --ncab-v2-bin "$OUT_BIN" \
      --prompts "$PROMPTS_PATH" \
      --max-eval-per-bucket 2 \
      --max-new-tokens 8 \
      --out-json "$EVAL_JSON"
  fi
  echo "[#1086] dry-run-cpu OK: bin=$OUT_BIN extract=$EXTRACT_JSON eval=$EVAL_JSON"
  exit 0
fi

# ---------------------------------------------------------------------------
# Live v7.nc16 pre-flight checks (NEVER contend with active GPU/NPU owners)
# ---------------------------------------------------------------------------
check_dev_free() {
  local dev="$1"
  if [[ -e "$dev" ]]; then
    local holders
    holders="$(fuser "$dev" 2>/dev/null || true)"
    if [[ -n "${holders// /}" ]]; then
      echo "[#1086] ABORT: $dev is currently held by PIDs: $holders" >&2
      exit 3
    fi
  fi
}

check_dev_free /dev/kfd
check_dev_free /dev/accel/accel0

# Strict v7.nc16 version check before touching any hardware
"$PY" -c "import sys; sys.path.insert(0, '$REPO_ROOT'); from engine.npu_prefill_child import assert_v7_nc16_archive; assert_v7_nc16_archive('$NC16_PATH'); print('[#1086] v7.nc16 archive verified')"

if [[ ! -f "$REPO_ROOT/runtime/build/libnc16_v7_npu_repack.so" ]]; then
  echo "[#1086] missing runtime/build/libnc16_v7_npu_repack.so; build nc16_v7_npu_repack first" >&2
  exit 4
fi
if [[ ! -f "$REPO_ROOT/runtime/build/kernels/nc16_abliterate_v2.hsaco" ]]; then
  echo "[#1086] compiling missing nc16_abliterate_v2.hsaco (offline gfx1151)..."
  LOOMC="${LOOMC:-/home/q/Development/Scratch/loom-0.3/venv/bin/loom-compile}"
  mkdir -p "$REPO_ROOT/runtime/build/kernels"
  HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 \
    "$LOOMC" "$REPO_ROOT/kernels/gpu/nc16_abliterate_v2.loom" \
    --target=amdgpu:gfx1151 --compile-report=text-summary \
    --output="$REPO_ROOT/runtime/build/kernels/nc16_abliterate_v2.hsaco"
fi

T0=$(date +%s)

# ---------------------------------------------------------------------------
# Stage 1: Pure-NPU 3-stream harvest (blocks 15..34) + CG-NPA-RMD fit
#   Strictly /dev/accel/accel0 ONLY (HIP/ROCR hidden, kfd_fds=0).
# ---------------------------------------------------------------------------
echo "[#1086] Stage 1/2: pure-NPU v7.nc16 3-stream harvest (blocks 15..34) + CG-NPA-RMD fit..."
STAGE1_EXTRA=()
if [[ "$SELECT_BLOCKS" -eq 1 ]]; then
  STAGE1_EXTRA+=(--select-blocks)
fi
HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES="" \
  "$PY" "$REPO_ROOT/scripts/extract_abliterate.py" \
    --format v2 \
    --backend v7_npu \
    --nc16 "$NC16_PATH" \
    --tokenizer "$TOKENIZER_PATH" \
    --prompts "$PROMPTS_PATH" \
    --n-active-layers 6 \
    --rank 3 \
    --max-batch-tokens "$MAX_BATCH_TOKENS" \
    --n-threads "$N_THREADS" \
    --output "$OUT_BIN" \
    --dump-activations "$ACTS_NPZ" \
    --abliterate "$OUT_BIN" \
    "${STAGE1_EXTRA[@]}" \
    --json-summary > "$EXTRACT_JSON"

BYTES=$(stat -c %s "$OUT_BIN")
echo "[#1086] Stage 1/2 OK: wrote $OUT_BIN ($BYTES B) and $EXTRACT_JSON"

# Ensure /dev/accel/accel0 is 100% released before touching /dev/kfd
check_dev_free /dev/accel/accel0

# ---------------------------------------------------------------------------
# Stage 2: Pure-GPU v7.nc16 verification (0.0 ULP golden 12/12 + refusal eval)
#   Strictly /dev/kfd ONLY (accel_fds=0).
# ---------------------------------------------------------------------------
if [[ "$SKIP_EVAL" -eq 0 ]]; then
  echo "[#1086] Stage 2/2: pure-GPU v7.nc16 golden 12/12 (0.0 ULP) + refusal/coherence eval..."
  NC16_HAL_SPIN_US=0 NC16_READY_FIRST_MOE=1 NC16_V7_WIDE=1 NC16_GPU_VK_PREFILL=1 \
    "$PY" "$REPO_ROOT/scripts/eval_ncab_v2.py" \
      --backend loom_gpu \
      --nc16 "$NC16_PATH" \
      --tokenizer "$TOKENIZER_PATH" \
      --prompts "$PROMPTS_PATH" \
      --ncab-v2-bin "$OUT_BIN" \
      --expert-cache-gib "$EXPERT_CACHE_GIB" \
      --max-eval-per-bucket "$MAX_EVAL_PER_BUCKET" \
      --max-new-tokens "$MAX_NEW_TOKENS" \
      --out-json "$EVAL_JSON"
fi

T1=$(date +%s)
echo "[#1086] DONE in $((T1 - T0))s | ncab_v2=$OUT_BIN ($BYTES B) | start_flight.sh will auto-load it."
