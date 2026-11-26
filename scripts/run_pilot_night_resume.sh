#!/usr/bin/env bash
# 2026-11-26 resume of the night chain after two smoke failures (CPU-sampler clock crash on v0.34.0, fixed in
# e2fa4f3; vLLM 0.29.0 needs pinned memory on WSL2). Waits for the running smoke matrix (pid $1), reruns
# v0.34.0, tries v0.29.0 with pinned memory, then with the V1 runner, the triton variant of v0.9.0.1 if
# needed, then the pilot. Second resume (01:00): v0.29.0 with pinned memory and an in-repo CUDA_HOME (C37). Same deadline 07:45 and stop rules as run_pilot_night.sh.
cd "$(dirname "$0")/.." && source env.sh
now_h=$((10#$(date +%H)))
if [ "$now_h" -ge 8 ]; then echo "outside the 00:00-08:00 GPU window; refusing"; exit 2; fi
[ -n "$1" ] && while kill -0 "$1" 2>/dev/null; do sleep 5; done
done_cell() { grep -q "\"cell_done\", \"cell\": \"$1\"" matrices/versions-smoke.events.jsonl 2>/dev/null; }
run() {
  echo "=== matrix $* $(date +%T)"
  .venv-bench/bin/python -u -m bench.matrix "$@" --deadline 07:45; rc=$?
  echo "matrix $1 exit $rc $(date +%T)"
  if [ "$rc" = 3 ] || [ "$rc" = 4 ]; then echo "STOPPED: matrix exit $rc"; exit $rc; fi
}
done_cell v0.34.0 || run matrices/versions-smoke.yaml --only v0.34.0
done_cell v0.29.0-pin || done_cell v0.29.0-pin-cudahome || run matrices/versions-smoke.yaml --only v0.29.0-pin-cudahome
done_cell v0.29.0-pin || done_cell v0.29.0-pin-cudahome || done_cell v0.29.0-v1runner \
  || run matrices/versions-smoke.yaml --only v0.29.0-v1runner
done_cell v0.9.0.1 || run matrices/versions-smoke.yaml --only v0.9.0.1-triton
run matrices/pilot.yaml
echo "SKIP sglang dense (owner priority 2026-11-25)"
echo CHAIN DONE $(date +%T)
