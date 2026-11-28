#!/bin/bash
# C51: regime-(a) rounds z01-z06 after the speed-up, with the 2 s telemetry sidecar and Windows counters on.
cd "$(dirname "$0")/../.." && source env.sh
out=results/nightrun-2026-11-27
[ "$(git branch --show-current)" = nightrun-2026-11-27 ] || exit 1
.venv-bench/bin/python -u scripts/nightrun/telemetry.py $out/telemetry_post.jsonl 2 & tel=$!
/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$(wslpath -w scripts/nightrun/wincounters.ps1)" >> $out/wincounters_post.jsonl 2>> $out/wincounters_post.err & win=$!
trap 'kill $tel $win 2>/dev/null; pkill -f wincounters.ps1 2>/dev/null' EXIT
.venv-bench/bin/python -u -m bench.matrix matrices/nightrun-post.yaml --deadline 06:52 --nvml-energy; echo "rc=$?"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
echo "POST DONE $(date +%T)"
