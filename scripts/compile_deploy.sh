#!/bin/bash
# compile all gpu .loom kernels WITHOUT sanitizer instrumentation for deployment.
# the --sanitizer=all gate is separate (scripts/compile_gate.sh, results/loom_compile_gate.log).
set -u
WT=${WT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
LOOMC=${LOOMC:-/home/q/Development/Scratch/loom-0.3/venv/bin/loom-compile}
OUT=${OUT:-$WT/runtime/build/kernels}
LOG=${LOG:-$WT/results/loom_compile_deploy.log}
mkdir -p "$OUT"
echo "=== loom compile deploy $(date -Is) ===" > "$LOG"
fail=0
for src in "$WT"/kernels/gpu/*.loom; do
  name=$(basename "$src" .loom)
  echo "--- $name" >> "$LOG"
  timeout 280 "$LOOMC" "$src" --target=amdgpu:gfx1151 \
      --compile-report=text-summary --output="$OUT/$name.hsaco" >> "$LOG" 2>&1
  rc=$?
  start=$(grep -n -- "--- $name" "$LOG" | tail -1 | cut -d: -f1)
  block=$(tail -n +"$start" "$LOG")
  bad=$(echo "$block" | grep -cE "hazards=[1-9]|spills=[1-9]|status=(FAIL|ERROR)")
  st=$(echo "$block" | grep -m1 -oE "status=[A-Z]+")
  echo "RESULT $name rc=$rc $st bad_lines=$bad" | tee -a "$LOG"
  if [ "$rc" -ne 0 ] || [ "$bad" -ne 0 ]; then fail=1; fi
done
if [ "$fail" -eq 0 ]; then echo "=== deploy result: ALL_PASS ===" | tee -a "$LOG"; else echo "=== deploy result: FAILURES_PRESENT ===" | tee -a "$LOG"; fi
exit $fail
