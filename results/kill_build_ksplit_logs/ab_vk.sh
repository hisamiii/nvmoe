#!/bin/bash
# Live 16-token verify_k A/B only (base a612f84 runtime vs this branch).
# Separate from ab.sh because live_vk_tokblk_bench.py opens the GPU synchronously
# and refuses when gpu_busy != 0, so each run needs a settle wait in front.
set -u
WT=/home/q/.local/share/seimei/worktrees/659f7961-nemochonk-kill-build-ksplit
PY=/home/q/Downloads/bin/python3
SO=/tmp/abso
PAIRS=${1:-5}
OUT=${2:-$WT/results/kill_build_ksplit_logs/ab_vk.log}
cd "$WT" || exit 1

use() {
  cp "$SO/libnc16_loom_hal.$1.so" "$WT/runtime/build/libnc16_loom_hal.so"
  cp "$SO/libnc16_decode.$1.so" "$WT/runtime/build/libnc16_decode.so"
}

settle() { # wait until gpu_busy hits 0 and /dev/kfd is free
  for _ in $(seq 1 120); do
    b=$(cat /sys/class/drm/card*/device/gpu_busy_percent 2>/dev/null | head -1)
    hold=$(fuser /dev/kfd 2>/dev/null | wc -w)
    [ "${b:-1}" = "0" ] && [ "$hold" = "0" ] && { sleep 2; return 0; }
    sleep 1
  done
  echo "# settle timeout"
}

{
  echo "# live 16-token verify_k A/B vs a612f84, $(date -Is)"
  for i in $(seq 1 "$PAIRS"); do
    for arm in base new; do
      settle
      use "$arm"
      echo "=== vk pair $i arm $arm ==="
      REPS=5 timeout 200 "$PY" tests/live_vk_tokblk_bench.py 2>&1 | tail -1
    done
  done
  use new
  echo "# done $(date -Is)"
} 2>&1 | tee "$OUT"
