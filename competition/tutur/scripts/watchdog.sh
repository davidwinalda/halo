#!/bin/bash
# Watch a long run and say clearly when it ends or stalls.
# Usage: scripts/watchdog.sh <process-pattern> <stall-minutes> <file-or-dir>...
# Exits with one line:
#   FINISHED  - no process matches the pattern any more
#   STUCK     - a process is alive but none of the watched files changed for <stall-minutes>
# Only Python processes count, so a shell whose command line quotes the
# pattern (this watchdog's launcher, a wait loop) is never mistaken for the job.
pattern="$1"; stall_min="$2"; shift 2
paths=("$@")

newest() {  # newest modification time (epoch seconds) among the watched paths
  find "${paths[@]}" -type f -exec stat -f %m {} + 2>/dev/null | sort -n | tail -1
}

while true; do
  pids=""
  for p in $(pgrep -f "$pattern"); do  # count Python processes only, never a shell that quotes the pattern
    ps -o comm= -p "$p" 2>/dev/null | grep -qi python && pids="$pids $p"
  done
  if [ -z "$pids" ]; then
    echo "FINISHED $(date '+%H:%M') - no process matches: $pattern"; exit 0
  fi
  last=$(newest); now=$(date +%s)
  idle=$(( (now - ${last:-$now}) / 60 ))
  if [ "$idle" -ge "$stall_min" ]; then
    echo "STUCK $(date '+%H:%M') - pids $pids alive, no file change for ${idle} min"; exit 1
  fi
  sleep 60
done
