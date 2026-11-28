#!/usr/bin/env bash
# Night run 2026-11-27 (window Fri 27 22:00 -> Sat 28 08:00 PST; hard stop 07:30: engines stopped, GPU free).
#   scripts/run_nightrun.sh core   Goal 1 + 1b: matrices/nightrun-drift.yaml (waits for 22:00 and an idle GPU)
#   scripts/run_nightrun.sh ext    Goal 1 extension after Goal 2: matrices/nightrun-ext.yaml until 07:00
# Telemetry sidecars (Linux 2 s, Windows ~15 s) run for the whole matrix and are stopped on exit.
cd "$(dirname "$0")/.." && source env.sh
mode=${1:?core|ext}
[ "$(git rev-parse --abbrev-ref HEAD)" = nightrun-2026-11-27 ] || { echo "not on branch nightrun-2026-11-27; refusing"; exit 2; }
start=$(date -d "2026-11-27 22:00" +%s)
while [ "$(date +%s)" -lt "$start" ]; do sleep 30; done
now_h=$((10#$(date +%H)))
if [ "$now_h" -ge 8 ] && [ "$now_h" -lt 22 ]; then echo "outside the 22:00-08:00 GPU window; refusing"; exit 2; fi
stop_at=$(date -d "2026-11-28 07:30" +%s)
left_min() { echo $(( (stop_at - $(date +%s)) / 60 )); }
# idle wait as night 2: 20 samples 30 s apart (10 min), memory < 3072 MiB and utilization <= 5 %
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
out=results/nightrun-2026-11-27
mkdir -p $out
wait_idle 30
.venv-bench/bin/python scripts/nightrun/nvml_counter_check.py $out/nvml_counter_check_idle_$mode.json > /dev/null
.venv-bench/bin/python -u scripts/nightrun/telemetry.py $out/telemetry.jsonl 2 & tel=$!
/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe -NoProfile -ExecutionPolicy Bypass \
  -File "$(wslpath -w scripts/nightrun/wincounters.ps1)" >> $out/wincounters.jsonl 2>> $out/wincounters.err & win=$!
trap 'kill $tel $win 2>/dev/null; pkill -f wincounters.ps1 2>/dev/null' EXIT
if [ "$mode" = core ]; then mx=matrices/nightrun-drift.yaml; dl=07:15; else mx=matrices/nightrun-ext.yaml; dl=07:00; fi
while true; do
  echo "=== matrix $mx $(date +%T)"
  .venv-bench/bin/python -u -m bench.matrix $mx --deadline $dl --nvml-energy; rc=$?
  echo "matrix $mx exit $rc $(date +%T)"
  [ "$rc" = 4 ] && { echo "STOPPED: matrix exit $rc"; exit $rc; }
  [ "$rc" = 3 ] || break
  echo "PAUSED: persistent utilization trip; waiting for 10 idle minutes $(date +%T)"
  wait_idle 20
done
# second pass reruns failed cells (done cells skipped, valid probes reused), as night 2 (C44)
[ "$(left_min)" -ge 45 ] && .venv-bench/bin/python -u -m bench.matrix $mx --deadline $dl --nvml-energy
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
pgrep -af "vllm|sglang" | grep -v pgrep || echo "no engine processes"
echo "CHAIN $mode DONE $(date +%T)"
