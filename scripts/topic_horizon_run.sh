#!/bin/bash
# topic-horizon eviction head: end-to-end replay runner (CPU only; never
# touches /dev/kfd or /dev/accel - the GPU is not needed for trace replay).
#
#   scripts/topic_horizon_run.sh [bin-dir] [h-dir] [head] [out-dir]
#
# steps: build bench trace bins from the captures, then run part 8 (topic) on
# the val / test / phase-switch traces at 3,596 and 4,000 slots.
set -u
WT=$(cd "$(dirname "$0")/.." && pwd)
BIN=${1:-/tmp/th_replay}
H=${2:-$WT/results/topic_horizon/h}
HEAD=${3:-$WT/results/topic_horizon/head.bin}
OUT=${4:-$WT/results/topic_horizon/logs}
WEIGHTS=${WEIGHTS:-4,8,16,32,64,1000}
STRIDES=${STRIDES:-8}
SLOTS=${SLOTS:-3596,4000}
mkdir -p "$BIN" "$OUT"

echo "=== build trace bins $(date -Is) ==="
/home/q/Downloads/bin/python3 "$WT/tests/topic_horizon_build_traces.py" \
  --src captures --taps "$WT/results/topic_horizon/taps" \
  --manifest "$WT/results/topic_horizon/manifest.json" \
  --bin-dir "$BIN" --h-dir "$H" || exit 1

# segment = phase-switch segment size for the post-switch hit metric
for spec in th_val:800 th_test:800 th_switch:256; do
  trace=${spec%%:*}
  seg=${spec##*:}
  log="$OUT/topic_${trace}.log"
  echo "=== replay $trace (segment $seg) -> $log $(date -Is) ==="
  HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= nice -n 10 \
    "$WT/runtime/build/bench_hopt_replay" \
    --part topic --trace "$trace" --slots "$SLOTS" \
    --bin-dir "$BIN" --pred-dir "$BIN" --h-dir "$H" \
    --head "$HEAD" --topic-weight "$WEIGHTS" --topic-stride "$STRIDES" \
    --segment "$seg" >"$log" 2>&1
  echo "  rc=$? $(grep -c 'topic-horizon' "$log") head rows"
done
echo "=== done $(date -Is) ==="
