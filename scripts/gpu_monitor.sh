#!/bin/bash
# sample GPU SCLK/MCLK/busy/power at 200ms while a bench runs; log to file
OUT=${1:-/tmp/gpu_monitor.log}
D=$(ls -d /sys/class/drm/card*/device 2>/dev/null | head -1)
echo "monitoring $D -> $OUT"
: > "$OUT"
end=$((SECONDS+280))
while [ $SECONDS -lt $end ]; do
  sclk=$(grep -m1 '\*' "$D/pp_dpm_sclk" 2>/dev/null | tr -d ' *' | tr '\n' ' ')
  mclk=$(grep -m1 '\*' "$D/pp_dpm_mclk" 2>/dev/null | tr -d ' *' | tr '\n' ' ')
  busy=$(cat "$D/gpu_busy_percent" 2>/dev/null)
  pw=$(cat "$D"/hwmon/hwmon*/power1_average 2>/dev/null | head -1)
  echo "$(date +%H:%M:%S.%N | cut -c1-12) sclk=$sclk mclk=$mclk busy=$busy power_uw=$pw" >> "$OUT"
  sleep 0.2
done
echo "monitor done" >> "$OUT"
