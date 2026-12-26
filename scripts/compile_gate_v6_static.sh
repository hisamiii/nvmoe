#!/bin/bash
# cpu-only loom compile gate for the v6 static audit (worktree-local).
#
# compiles every kernels/gpu/*.loom for amdgpu:gfx1151 with --sanitizer=all
# (loom-compile is a cpu compiler; it only writes hsaco files, no gpu access)
# and enforces per kernel:
#   rc == 0, summary status=OK
#   schedule hazards=0, allocation spills=0
#   per-entry hazard_gaps=0 and spills=0 (worst entry)
#   scf.while == 0 in the pre-scf-to-cfg IR dump AND in the .loom source
#
# outputs:
#   /tmp/san/v6_static_gate/<name>.hsaco   (sanitizer=all builds; NEVER the
#                                           production runtime/build/kernels/
#                                           dir, see #1046: a sanitizer hsaco
#                                           must never overwrite a deploy build)
#   runtime/build/loom_ir/<name>.report.txt  (compile report, git-ignored)
#   runtime/build/loom_ir/<name>.prescf.ir.txt (pre-scf-to-cfg IR, git-ignored)
#   results/loom_compile_gate_v6_static.log           (human log, committed)
#   results/loom_compile_gate_v6_static.tsv           (per-kernel table, committed)
#
# usage: bash scripts/compile_gate_v6_static.sh [kernel-name-substring ...]
set -u
WT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
LOOMC=${LOOMC:-/home/q/Development/Scratch/loom-0.3/venv/bin/loom-compile}
OUT=/tmp/san/v6_static_gate
PROD=$WT/runtime/build/kernels
IRDIR=$WT/runtime/build/loom_ir
LOG=$WT/results/loom_compile_gate_v6_static.log
TSV=$WT/results/loom_compile_gate_v6_static.tsv
rm -rf "$OUT"
mkdir -p "$OUT" "$IRDIR" "$WT/results"

filters=("$@")

echo "=== loom compile gate (v6 static audit) $(date -Is) ===" > "$LOG"
echo "wt=$WT" >> "$LOG"
echo "loomc=$LOOMC" >> "$LOG"
printf "kernel\trc\tstatus\thazards\tspills\tentry_hazard_gaps_max\tentry_spills_max\tscf_while_ir\tscf_while_src\tentries\thsaco_bytes\tresult\n" > "$TSV"

fail=0
for src in "$WT"/kernels/gpu/*.loom; do
  name=$(basename "$src" .loom)
  if [ "${#filters[@]}" -gt 0 ]; then
    skip=1
    for f in "${filters[@]}"; do
      case "$name" in *"$f"*) skip=0 ;; esac
    done
    [ "$skip" -eq 1 ] && continue
  fi
  klog=$IRDIR/$name.report.txt
  ir=$IRDIR/$name.prescf.ir.txt
  rm -f "$klog" "$ir" "$OUT/$name.hsaco"
  echo "--- $name" >> "$LOG"
  timeout 280 "$LOOMC" "$src" --target=amdgpu:gfx1151 --sanitizer=all \
      --compile-report=text-summary --compile-report-output="$klog" \
      --dump-ir-before=scf-to-cfg --dump-ir-output="$ir" \
      --output="$OUT/$name.hsaco" > "$IRDIR/$name.stdout.log" 2>&1
  rc=$?

  st=$(grep -m1 -oE "status=[A-Z]+" "$klog" 2>/dev/null | head -1 | cut -d= -f2)
  hz=$(grep -m1 -oE "hazards=[0-9]+" "$klog" 2>/dev/null | head -1 | cut -d= -f2)
  sp=$(grep -m1 -oE "spills=[0-9]+" "$klog" 2>/dev/null | head -1 | cut -d= -f2)
  eg=$(grep -oE "hazard_gaps=[0-9]+" "$klog" 2>/dev/null | cut -d= -f2 | sort -n | tail -1)
  es=$(grep -oE "spills=[0-9]+" "$klog" 2>/dev/null | cut -d= -f2 | sort -n | tail -1)
  entries=$(grep -c "^COMPILE-REPORT: entry\[" "$klog" 2>/dev/null)
  if [ -f "$ir" ]; then
    sw_ir=$(grep -ac "scf\.while" "$ir")
  else
    sw_ir="na"
  fi
  sw_src=$(grep -ac "scf\.while" "$src")
  hsaco_bytes=$(stat -c %s "$OUT/$name.hsaco" 2>/dev/null || echo 0)

  bad=0
  [ "$rc" -ne 0 ] && bad=1
  [ "$st" != "OK" ] && bad=1
  [ "${hz:-1}" != "0" ] && bad=1
  [ "${sp:-1}" != "0" ] && bad=1
  [ -n "$eg" ] && [ "$eg" != "0" ] && bad=1
  [ -n "$es" ] && [ "$es" != "0" ] && bad=1
  [ "$sw_ir" != "na" ] && [ "$sw_ir" != "0" ] && bad=1
  [ "$sw_src" != "0" ] && bad=1
  [ "$hsaco_bytes" -eq 0 ] && bad=1
  [ "$bad" -eq 1 ] && fail=1
  res=$([ "$bad" -eq 0 ] && echo PASS || echo FAIL)

  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
    "$name" "$rc" "${st:-none}" "${hz:-na}" "${sp:-na}" "${eg:-na}" "${es:-na}" \
    "$sw_ir" "$sw_src" "${entries:-0}" "$hsaco_bytes" "$res" >> "$TSV"
  echo "RESULT $name rc=$rc status=${st:-none} hazards=${hz:-na} spills=${sp:-na} entry_hazard_gaps_max=${eg:-na} entry_spills_max=${es:-na} scf_while_ir=$sw_ir scf_while_src=$sw_src entries=${entries:-0} hsaco_bytes=$hsaco_bytes $res" | tee -a "$LOG"
done

# #1046 purity check: production hsacos in runtime/build/kernels/ must NOT
# carry sanitizer instrumentation (they are deploy builds from
# scripts/compile_deploy.sh, compiled WITHOUT --sanitizer=all).
if [ -d "$PROD" ]; then
  for prod in "$PROD"/*.hsaco; do
    [ -e "$prod" ] || continue
    if nm "$prod" 2>/dev/null | grep -qiE '__asan|__ubsan|__sanitizer|__msan|__tsan'; then
      echo "RESULT production_purity FAIL $prod carries sanitizer symbols" | tee -a "$LOG"
      fail=1
    fi
  done
  echo "production purity check done (dir=$PROD)" >> "$LOG"
fi

if [ "$fail" -eq 0 ]; then
  echo "=== gate result: ALL_PASS ===" | tee -a "$LOG"
else
  echo "=== gate result: FAILURES_PRESENT ===" | tee -a "$LOG"
fi
exit $fail
