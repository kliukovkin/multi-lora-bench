#!/usr/bin/env bash
# 2026-11-26 owner reorder: switch the running pilot matrix (pid $1, old order, no wall cap) to the new order at
# the next cell boundary (SIGINT during the new cell's 60 s idle calibration, before any engine launches), or
# truncate merged-n20-z1.2 at its 30 min cap (epoch $2), then restart the pilot with the new order and code.
cd "$(dirname "$0")/.." && source env.sh
M=$1; CAP=$2; EV=matrices/pilot.events.jsonl; n0=$(wc -l < $EV); why=""
while kill -0 $M 2>/dev/null; do
  if tail -n +$((n0+1)) $EV | grep -q '"event": "cell_start"'; then why=boundary; break; fi
  if [ "$(date +%s)" -ge "$CAP" ]; then why=cap; break; fi
  sleep 2
done
if [ -z "$why" ]; then
  if tail -n 5 logs/pilot_night.log | grep -q "STOPPED"; then echo "matrix stopped itself (see log); not restarting"; exit 3; fi
  why=exited
fi
echo "=== switchover: $why $(date +%T)"
if kill -0 $M 2>/dev/null; then kill -INT $M; while kill -0 $M 2>/dev/null; do sleep 2; done; fi
if [ "$why" = cap ] && ! grep -q '"cell_done", "cell": "merged-n20-z1.2"' $EV; then
  d=$(grep '"cell_start", "cell": "merged-n20-z1.2"' $EV | tail -1 | sed 's/.*"dir": "\([^"]*\)".*/\1/')
  echo "{\"event\": \"cell_done\", \"cell\": \"merged-n20-z1.2\", \"dir\": \"$d\", \"truncated\": \"wall cap 30 min (01:53:38-02:23:38 PST), stopped by scripts/pilot_switchover.sh; valid probes kept\", \"utc\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\"}" >> $EV
  echo "merged-n20-z1.2 recorded as truncated"
fi
pgrep -af "vllm.entrypoints|swap_proxy" | grep -v pgrep && { echo "engine processes still alive; not restarting"; exit 5; }
echo "=== resume-6 $(date +%T): pilot, owner order + wall caps"
.venv-bench/bin/python -u -m bench.matrix matrices/pilot.yaml --deadline 07:45; rc=$?
echo "matrix pilot exit $rc $(date +%T)"; echo "CHAIN DONE $(date +%T)"; exit $rc
