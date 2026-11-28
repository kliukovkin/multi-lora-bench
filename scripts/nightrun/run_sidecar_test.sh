#!/bin/bash
# C50: one reference-cell round each with the 2 s telemetry sidecar off (y01), on (y02), off (y03).
cd "$(dirname "$0")/../.." && source env.sh
out=results/nightrun-2026-11-27
[ "$(git branch --show-current)" = nightrun-2026-11-27 ] || exit 1
for c in y01 y02 y03; do
  if [ $c = y02 ]; then .venv-bench/bin/python -u scripts/nightrun/telemetry.py $out/telemetry_sidecar_y02.jsonl 2 & tel=$!; fi
  echo "=== $c $(date +%T) sidecar=$([ $c = y02 ] && echo on || echo off)"
  .venv-bench/bin/python -u -m bench.matrix matrices/nightrun-sidecar-$c.yaml --deadline 06:50 --nvml-energy; echo "rc=$?"
  [ $c = y02 ] && kill $tel
done
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
echo "SIDECAR TEST DONE $(date +%T)"
