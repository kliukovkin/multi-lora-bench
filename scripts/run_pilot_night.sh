#!/usr/bin/env bash
# Task 5 GPU night (22:00-07:45 PST window): release smoke test, then the pilot, then the SGLang dense
# cell if >= 75 min remain. Every matrix gets --deadline 07:45; a guard trip (3) or adapter failure (4)
# stops the chain.
cd "$(dirname "$0")/.." && source env.sh
now_h=$((10#$(date +%H)))
if [ "$now_h" -ge 8 ] && [ "$now_h" -lt 22 ]; then echo "outside the 22:00-08:00 GPU window; refusing"; exit 2; fi
left_min() { local t; t=$(date -d "07:45" +%s); [ "$t" -lt "$(date +%s)" ] && t=$(date -d "tomorrow 07:45" +%s); echo $(( (t - $(date +%s)) / 60 )); }
run() {
  echo "=== matrix $* $(date +%T)"
  .venv-bench/bin/python -u -m bench.matrix "$@" --deadline 07:45; rc=$?
  echo "matrix $1 exit $rc $(date +%T)"
  if [ "$rc" = 3 ] || [ "$rc" = 4 ]; then echo "STOPPED: matrix exit $rc"; exit $rc; fi
}
run matrices/versions-smoke.yaml --only v0.34.0 v0.29.0 v0.9.0.1
grep -q '"cell_done", "cell": "v0.9.0.1"' matrices/versions-smoke.events.jsonl 2>/dev/null \
  || run matrices/versions-smoke.yaml --only v0.9.0.1-triton
run matrices/pilot.yaml
if [ "$(left_min)" -ge 75 ]; then run matrices/stage0b-dense.yaml; else echo "SKIP sglang dense ($(left_min) min left)"; fi
echo CHAIN DONE $(date +%T)
