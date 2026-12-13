#!/usr/bin/env bash
# Paper 1, B2 extra cells (council 2026-12-05). Keeps the main run's files aside, then provisions and runs b2-extra.
set -uo pipefail
W=/workspace/b2; cd "$W"
mkdir -p main_run
if [ ! -e main_run/.moved ]; then
for f in results_small.tgz results_full.tgz summary.txt stage.log chain.log DONE_STAGE DONE_CHAIN SOURCE_COMMIT; do [ -e "$f" ] && mv -n "$f" main_run/; done
mv -n matrix_*.log *.events.jsonl main_run/ 2>/dev/null
mkdir -p main_run/yaml; mv -n b2-main*.yaml b2-rehearsal*.yaml main_run/yaml/ 2>/dev/null
touch main_run/.moved
fi
sed -i 's/MPS="${2:-b2-rehearsal-mps}"/MPS="${2-b2-rehearsal-mps}"/' b2_stage.sh
grep -n '^MAIN=' b2_stage.sh
ls main_run | head -40
exec bash b2_stage.sh "b2-extra" "" 30600
