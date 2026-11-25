#!/usr/bin/env bash
# Task 3 GPU chain after the binding matrix: correctness (4 arms), first-probe matrix, dense matrix.
# Hard stop 07:45 PST: a correctness run starts only with >= 20 min left; matrices get --deadline.
cd "$(dirname "$0")/.." && source env.sh
left_min() { echo $(( ( $(date -d "07:45" +%s) - $(date +%s) ) / 60 )); }
corr() {
  if [ "$(left_min)" -lt 20 ]; then echo "SKIP correctness $* (only $(left_min) min left)"; return 0; fi
  echo "=== correctness $* $(date +%T)"
  out=$(timeout 2400 .venv-bench/bin/python -u -m bench.correctness.check "$@" 2>&1); rc=$?
  grep -vE "Loading|it/s\]|^\s*$" <<<"$out" | tail -40; echo "exit $rc"
  grep -q GuardTripped <<<"$out" && { echo "STOPPED: guard"; exit 3; }
  return 0
}
corr --engine vllm --tag corr2
corr --engine vllm --env VLLM_BATCH_INVARIANT=1 --tag corr2-batchinv
corr --engine sglang --tag corr2
corr --engine sglang --deterministic --tag corr2-determ
for m in stage0b-firstprobe stage0b-dense; do
  echo "=== matrix $m $(date +%T)"
  .venv-bench/bin/python -u -m bench.matrix matrices/$m.yaml --deadline 07:45; rc=$?
  echo "matrix $m exit $rc"
  [ "$rc" = 3 ] || [ "$rc" = 4 ] && { echo "STOPPED: matrix exit $rc"; exit $rc; }
  [ "$(left_min)" -lt 10 ] && { echo "deadline reached"; break; }
done
echo CHAIN DONE $(date +%T)
