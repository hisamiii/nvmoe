#!/usr/bin/env bash
# #1018 Crystal-Ball r=256 INT8 turnkey live runner (v7.nc16-ready).
#
# Stages: preflight -> slab calibration -> pure-NPU trace capture -> ROCm BF16 eager train
#         -> export models/crystalball_r256_int8.bin -> AVX-512 VNNI parity/latency sanity.
#
# Live mode (default) expects the hardware to be free: capture runs 100% pure-NPU on
# /dev/accel/accel0 with HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES=""
# (zero /dev/kfd opens), then training runs eager ROCm BF16 on the GPU with
# ROCFFT_RTC_PROCESS=0 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 (zero torch.compile,
# zero expandable_segments, <= 10 GiB peak RSS cap). Wall-time target ~15 min @ 1M tokens.
#
# --dry-run: CPU-only end-to-end wiring test (synthetic capture + CPU train + sanity),
# zero GPU/NPU touches. Use this to validate the pipeline while hardware is busy.
#
# env overrides: NC16_PYTHON, NC16_PATH, NC16_CB_MODEL_DIR, NC16_CB_TRACE_DIR,
#                NC16_CB_OUT_BIN, NC16_CB_TOKENS, NC16_CB_EPOCHS, NC16_CB_MAX_RSS_GIB

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${NC16_PYTHON:-/home/q/Development/Scratch/loom-0.3/venv/bin/python3}"
NC16_PATH="${NC16_PATH:-$REPO_ROOT/models/nemochonk-nano-95b-mxfp4-v7.nc16}"
MODEL_DIR="${NC16_CB_MODEL_DIR:-/home/q/Downloads/NemoChonk-Nano-95B-A7B-MXFP4/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL}"
TRACE_DIR="${NC16_CB_TRACE_DIR:-/home/q/Development/Scratch/trace_1m_v7}"
OUT_BIN="${NC16_CB_OUT_BIN:-$REPO_ROOT/models/crystalball_r256_int8.bin}"
TOKENS="${NC16_CB_TOKENS:-1000000}"
EPOCHS="${NC16_CB_EPOCHS:-4}"
MAX_RSS_GIB="${NC16_CB_MAX_RSS_GIB:-10}"

DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help) sed -n '2,18p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown arg: $arg (try --help)" >&2; exit 2 ;;
  esac
done

log() { echo "[run_1018] $*"; }
die() { echo "[run_1018] ERROR: $*" >&2; exit 1; }

[ -x "$PY" ] || die "python not executable: $PY (set NC16_PYTHON)"

if [ "$DRY_RUN" = "1" ]; then
  TOKENS="${NC16_CB_TOKENS:-12000}"
  TRACE_DIR="$(mktemp -d /tmp/cb1018_dryrun.XXXXXX)"
  OUT_BIN="$TRACE_DIR/crystalball_r256_int8.bin"
  log "dry-run mode: CPU-only wiring test (trace_dir=$TRACE_DIR)"
fi

mkdir -p "$TRACE_DIR" "$(dirname "$OUT_BIN")"

# ---- stage 0/5: preflight ----------------------------------------------------
if [ "$DRY_RUN" = "0" ]; then
  [ -f "$NC16_PATH" ] || die "nc16 archive missing: $NC16_PATH"
  [ -d "$MODEL_DIR" ] || die "safetensors model dir missing: $MODEL_DIR (set NC16_CB_MODEL_DIR)"
  [ -e /dev/accel/accel0 ] || die "/dev/accel/accel0 missing (NPU not available)"
  log "preflight ok: nc16=$NC16_PATH model_dir=$MODEL_DIR"
fi

# ---- stage 1/5: slab calibration from the real archive TOC (CPU-only pread) --
SLAB_FULL_MIB=""
if [ -f "$NC16_PATH" ]; then
  SLAB_STATS="$("$PY" - "$REPO_ROOT" "$NC16_PATH" <<'PYEOF'
import sys
sys.path.insert(0, sys.argv[1])
from engine.crystalball_head import measure_slab_bytes_from_nc16_file
s = measure_slab_bytes_from_nc16_file(sys.argv[2])
print(f"{s['mean_full_slab_mib']:.6f} {s['mean_w1_slab_mib']:.6f} v{s['version']} {s['n_moe_layers']}x{s['n_experts']}")
PYEOF
)"
  read -r SLAB_FULL_MIB SLAB_W1_MIB NC16_VER NC16_GEOM <<< "$SLAB_STATS"
  log "slab calibration: nc16 $NC16_VER geom=$NC16_GEOM mean_full=${SLAB_FULL_MIB} MiB mean_w1=${SLAB_W1_MIB} MiB"
else
  log "slab calibration: $NC16_PATH not present; using built-in v7.measured defaults"
fi

# ---- stage 2/5: pure-NPU trace capture (GPU fully hidden, zero /dev/kfd) -----
CAPTURE_ARGS=(--out-dir "$TRACE_DIR" --tokens "$TOKENS" --nc16-path "$NC16_PATH")
if [ "$DRY_RUN" = "1" ]; then
  CAPTURE_ARGS+=(--dry-run-synthetic --no-local-scan)
else
  CAPTURE_ARGS+=(--model-dir "$MODEL_DIR")
fi
# Optional live-capture RSS cap override (capture floors it at 12 GiB internally;
# raise only if VmHWM legitimately needs more headroom on this 30 GiB box).
if [ -n "${NC16_CB_CAPTURE_MAX_RSS_GIB:-}" ]; then
  CAPTURE_ARGS+=(--max-rss-gib "$NC16_CB_CAPTURE_MAX_RSS_GIB")
fi
# Optional shard size override: per-superbatch CPU expert-weight packing is roughly
# constant, so few large shards amortize it far better than many small ones.
if [ -n "${NC16_CB_SHARD_TOKENS:-}" ]; then
  CAPTURE_ARGS+=(--shard-tokens "$NC16_CB_SHARD_TOKENS")
fi
# Optional fast backend: capture via the #1092 fast pure-NPU prefill path
# (run_v7_pure_npu_prefill + #1018 trace tap) instead of the legacy
# safetensors block loop. Strongly recommended for live captures.
if [ "${NC16_CB_FAST_BACKEND:-0}" = "1" ]; then
  CAPTURE_ARGS+=(--fast-backend)
fi
log "stage 2/5: capture ($TOKENS tokens) -> $TRACE_DIR"
env HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES="" \
  "$PY" "$REPO_ROOT/scripts/capture_1m_npu_trace.py" "${CAPTURE_ARGS[@]}"

# ---- stage 3/5: eager ROCm BF16 train + INT8 export --------------------------
TRAIN_ARGS=(--trace-dir "$TRACE_DIR" --out-bin "$OUT_BIN" --rank 256 --epochs "$EPOCHS"
            --no-compile --max-rss-gib "$MAX_RSS_GIB"
            --report-json "$TRACE_DIR/train_report.json")
if [ -n "$SLAB_FULL_MIB" ]; then
  TRAIN_ARGS+=(--slab-full-mib "$SLAB_FULL_MIB")
fi
if [ "$DRY_RUN" = "1" ]; then
  TRAIN_ARGS+=(--device cpu)
  log "stage 3/5: CPU train (dry-run) -> $OUT_BIN"
  "$PY" "$REPO_ROOT/scripts/train_crystalball_1018.py" "${TRAIN_ARGS[@]}"
else
  TRAIN_ARGS+=(--device rocm)
  log "stage 3/5: eager ROCm BF16 train -> $OUT_BIN"
  env ROCFFT_RTC_PROCESS=0 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 \
    "$PY" "$REPO_ROOT/scripts/train_crystalball_1018.py" "${TRAIN_ARGS[@]}"
fi

# ---- stage 4/5: export verification (hard <= 5.5 MiB gate) -------------------
[ -f "$OUT_BIN" ] || die "export missing: $OUT_BIN"
BIN_BYTES="$(stat -c%s "$OUT_BIN")"
[ "$BIN_BYTES" -le 5767168 ] || die "bin too large: $BIN_BYTES B > 5.5 MiB (5767168 B)"
log "stage 4/5: exported $OUT_BIN ($(awk "BEGIN{printf \"%.4f\", $BIN_BYTES/1048576}") MiB)"

# ---- stage 5/5: AVX-512 VNNI loader parity/latency sanity (CPU-only) ---------
log "stage 5/5: VNNI parity/latency sanity on $OUT_BIN"
env HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES="" \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$PY" "$REPO_ROOT/scripts/crystalball_bin_sanity.py" --bin "$OUT_BIN" \
    --json "$TRACE_DIR/sanity_metrics.json"

log "done. bin=$OUT_BIN trace=$TRACE_DIR"
if [ "$DRY_RUN" = "0" ]; then
  log "next: scripts/start_flight.sh auto-detects $OUT_BIN (or set NC16_CRYSTALBALL_BIN)"
fi
