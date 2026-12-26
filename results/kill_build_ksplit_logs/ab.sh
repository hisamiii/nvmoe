#!/bin/bash
# Interleaved A/B vs a612f84: baseline runtime .so vs this branch's runtime .so.
# Kernels are byte-identical across both arms (no .loom change on this branch),
# so this isolates the HAL change. Usage: ab.sh <pairs_k1> <pairs_vk> <out>
set -u
WT=/home/q/.local/share/seimei/worktrees/659f7961-nemochonk-kill-build-ksplit
PY=/home/q/Downloads/bin/python3
SO=/tmp/abso
K1_PAIRS=${1:-3}
VK_PAIRS=${2:-5}
OUT=${3:-$WT/results/kill_build_ksplit_logs/ab.log}
cd "$WT" || exit 1

use() { # $1 = base|new
  cp "$SO/libnc16_loom_hal.$1.so" "$WT/runtime/build/libnc16_loom_hal.so"
  cp "$SO/libnc16_decode.$1.so" "$WT/runtime/build/libnc16_decode.so"
}

{
  echo "# interleaved A/B vs a612f84, $(date -Is), DPM=auto, gfx1151 40CU"
  echo "# arm base = a612f84 runtime, arm new = branch runtime (HAL: spin wait + profile fix)"
  for i in $(seq 1 "$K1_PAIRS"); do
    for arm in base new; do
      use "$arm"
      echo "=== k1 pair $i arm $arm ==="
      timeout 200 "$PY" tests/bench_k1_v5_72l.py --mode e2e_gpu --n-tokens 12 2>&1 \
        | grep -E "GPU-ONLY|cpp_per_tok|greedy_tokens"
    done
  done
  for i in $(seq 1 "$VK_PAIRS"); do
    for arm in base new; do
      use "$arm"
      echo "=== vk pair $i arm $arm ==="
      REPS=5 timeout 200 "$PY" tests/live_vk_tokblk_bench.py 2>&1 | tail -1
    done
  done
  use new
  echo "# done $(date -Is)"
} 2>&1 | tee "$OUT"
