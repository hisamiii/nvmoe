#!/bin/bash
# compile all gpu .loom kernels with sanitizer gate; log per-kernel status
set -u
WT=/home/q/.local/share/seimei/worktrees/e1828a88-nemochonk-gpu-22ms-v6
LOOMC=/home/q/Development/Scratch/loom-0.3/venv/bin/loom-compile
OUT=$WT/runtime/build/kernels
LOG=$WT/results/loom_compile_gate.log
mkdir -p "$OUT"
echo "=== loom compile gate $(date -Is) ===" > "$LOG"
fail=0
for src in "$WT"/kernels/gpu/*.loom; do
  name=$(basename "$src" .loom)
  echo "--- $name" >> "$LOG"
  timeout 280 "$LOOMC" "$src" --target=amdgpu:gfx1151 --sanitizer=all \
      --compile-report=text-summary --output="$OUT/$name.hsaco" >> "$LOG" 2>&1
  rc=$?
  # scan only this kernel's block (from its marker to the next marker or EOF)
  start=$(grep -n -- "--- $name" "$LOG" | tail -1 | cut -d: -f1)
  block=$(tail -n +"$start" "$LOG")
  hz=$(echo "$block" | grep -oE "hazards=[0-9]+" | sort -u | tr '\n' ',')
  sp=$(echo "$block" | grep -oE "spills=[0-9]+" | sort -u | tr '\n' ',')
  bad=$(echo "$block" | grep -cE "hazards=[1-9]|spills=[1-9]|status=(FAIL|ERROR)")
  st=$(echo "$block" | grep -m1 -oE "status=[A-Z]+")
  echo "RESULT $name rc=$rc $st hazards{$hz} spills{$sp} bad_lines=$bad" | tee -a "$LOG"
  if [ "$rc" -ne 0 ] || [ "$bad" -ne 0 ]; then fail=1; fi
done
if [ "$fail" -eq 0 ]; then echo "=== gate result: ALL_PASS ===" | tee -a "$LOG"; else echo "=== gate result: FAILURES_PRESENT ===" | tee -a "$LOG"; fi
exit $fail
