#!/bin/bash
# cpu-only wrapper: run a command and sample the peak RSS (KiB) of its whole
# descendant process tree every second (robust to setsid/pgid forking).
# usage: run_tree_rss_sampler.sh <rcfile> <peakfile> <logfile> <command...>
set -u
RCFILE=$1; PEAKFILE=$2; LOGFILE=$3; shift 3
rm -f "$RCFILE" "$PEAKFILE"
WT=/home/q/.local/share/seimei/worktrees/7d95b0dc-nemochonk-unify-cpu-pre
cd "$WT"
HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 bash -c "$*; echo \$? > '$RCFILE'" > "$LOGFILE" 2>&1 &
root=$!
peak=0
while [ ! -f "$RCFILE" ]; do
  cur=$(ps -eo pid=,ppid=,rss= | awk -v root="$root" '
    { ppid[$1]=$2; rss[$1]=$3; ids[++n]=$1 }
    END {
      intree[root]=1; changed=1
      while (changed) {
        changed=0
        for (i=1;i<=n;i++) { p=ids[i]
          if (!(p in intree) && (ppid[p] in intree)) { intree[p]=1; changed=1 } }
      }
      s=0; for (p in intree) s+=rss[p]; print s+0
    }')
  [ "$cur" -gt "$peak" ] && peak=$cur
  sleep 1
done
sleep 1
cur=$(ps -eo pid=,ppid=,rss= | awk -v root="$root" '
    { ppid[$1]=$2; rss[$1]=$3; ids[++n]=$1 }
    END {
      intree[root]=1; changed=1
      while (changed) {
        changed=0
        for (i=1;i<=n;i++) { p=ids[i]
          if (!(p in intree) && (ppid[p] in intree)) { intree[p]=1; changed=1 } }
      }
      s=0; for (p in intree) s+=rss[p]; print s+0
    }')
[ "$cur" -gt "$peak" ] && peak=$cur
rc=$(cat "$RCFILE")
echo "RC=$rc PEAK_TREE_RSS_KIB=$peak PEAK_TREE_RSS_GIB=$(awk "BEGIN{printf \"%.3f\", $peak/1048576}")" | tee "$PEAKFILE"
