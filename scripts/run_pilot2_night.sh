#!/usr/bin/env bash
# Task 6 GPU night (window 22:00-08:00 PST, engine launches stop by 07:45): wait for an idle GPU, then
#   pilot2.yaml (groups A-D), the vLLM 0.29.0 smoke cell and, if it runs, pilot2-v029.yaml (group E), then the
#   SGLang dense cell (group F) if >= 75 min remain. Every matrix gets --deadline 07:45; a guard trip (3) or
#   adapter failure (4) stops the chain.
cd "$(dirname "$0")/.." && source env.sh
# WINDOW_START_H: first hour of the owner's GPU window (default 22; 15 for the owner's 2026-11-26 early start)
start_h=${WINDOW_START_H:-22}
now_h=$((10#$(date +%H)))
if [ "$now_h" -ge 8 ] && [ "$now_h" -lt "$start_h" ]; then echo "outside the ${start_h}:00-08:00 GPU window; refusing"; exit 2; fi
left_min() { local t; t=$(date -d "07:45" +%s); [ "$t" -lt "$(date +%s)" ] && t=$(date -d "tomorrow 07:45" +%s); echo $(( (t - $(date +%s)) / 60 )); }
# idle wait: 20 consecutive samples 30 s apart (10 min) with GPU memory < 3072 MiB (C35) and utilization <= 5 %;
# gives up when fewer than $1 minutes remain before 07:45
wait_idle() {
  local ok=0
  while [ "$ok" -lt 20 ]; do
    [ "$(left_min)" -lt "$1" ] && { echo "GAVE UP: GPU not idle with $(left_min) min left $(date +%T)"; exit 5; }
    read m u < <(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
    if [ "$m" -lt 3072 ] && [ "$u" -le 5 ]; then ok=$((ok+1)); else ok=0; echo "$(date +%T) busy: mem=$m util=$u"; fi
    [ "$ok" -lt 20 ] && sleep 30
  done
  echo "=== GPU idle for 10 min; starting $(date +%T)"
}
wait_idle 105
# C43: exit 3 (utilization stayed busy > 10 min) no longer ends the chain: wait for 10 idle minutes and resume the
# same matrix (it skips finished cells and reuses valid probes). Exit 4 (adapter assertion) still stops.
run() {
  while true; do
    echo "=== matrix $* $(date +%T)"
    .venv-bench/bin/python -u -m bench.matrix "$@" --deadline 07:45; rc=$?
    echo "matrix $1 exit $rc $(date +%T)"
    [ "$rc" = 4 ] && { echo "STOPPED: matrix exit $rc"; exit $rc; }
    [ "$rc" = 3 ] || return 0
    echo "PAUSED: persistent utilization trip; waiting for 10 idle minutes $(date +%T)"
    wait_idle 20
  done
}
run matrices/pilot2.yaml
run matrices/pilot2.yaml   # C44: second pass reruns reopened/failed cells (done cells skipped, valid probes reused)
grep -q '"cell_done", "cell": "v0.29.0-pin-cudahome"' matrices/versions-smoke.events.jsonl 2>/dev/null \
  || run matrices/versions-smoke.yaml --only v0.29.0-pin-cudahome
if grep -q '"cell_done", "cell": "v0.29.0-pin-cudahome"' matrices/versions-smoke.events.jsonl; then
  run matrices/pilot2-v029.yaml
else echo "SKIP group E: vLLM 0.29.0 smoke cell did not complete"; fi
run matrices/pilot2.yaml   # C46: third pass runs group B rounds 4-6 (appended to pilot2.yaml after the second pass loaded it)
if [ "$(left_min)" -ge 75 ]; then run matrices/stage0b-dense.yaml; else echo "SKIP group F sglang dense ($(left_min) min left)"; fi
echo "CHAIN DONE $(date +%T)"
