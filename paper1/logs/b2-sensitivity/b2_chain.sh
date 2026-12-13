#!/usr/bin/env bash
# Paper 1, stage B2 chain: take over from b2_stage.sh once provisioning is done, run the rehearsal,
# derive the main matrices from its knees and run them, save to the volume throughout, stop the pod.
set -uo pipefail
W=/workspace/b2; R=/root/mlb; cd "$W"
exec > >(tee -a "$W/chain.log") 2>&1
LIMIT_S="${1:-57600}"
log() { echo "[chain $(date -u +%T) +${SECONDS}s] $*"; }
stop_pod() { runpodctl stop pod "${RUNPOD_POD_ID:-none}"; }
ALL="b2-rehearsal b2-rehearsal-mps b2-main b2-main-mps"
save() {
  [ -d "$R/results" ] || return 0
  ( cd "$R"
    cp matrices/*.events.jsonl matrices/b2-main*.yaml SOURCE_COMMIT "$W/" 2>/dev/null
    tar czf "$W/results_small.tgz.tmp" --exclude='*.jsonl' --exclude='*.log' results 2>/dev/null && mv "$W/results_small.tgz.tmp" "$W/results_small.tgz"
    tar czf "$W/results_full.tgz.tmp" results 2>/dev/null && mv "$W/results_full.tgz.tmp" "$W/results_full.tgz"
    .venv-bench/bin/python scripts/b2/b2_summary.py $ALL > "$W/summary.txt.tmp" 2>&1 && mv "$W/summary.txt.tmp" "$W/summary.txt" )
}
finish() { log "FINISH $1"; save; cat "$W/summary.txt" 2>/dev/null; touch "$W/DONE_CHAIN"; stop_pod; exit 0; }
command -v runpodctl >/dev/null && [ -n "${RUNPOD_POD_ID:-}" ] || { log "ABORT: runpodctl or RUNPOD_POD_ID missing"; exit 1; }
( sleep "$LIMIT_S"; echo "[chain WATCHDOG $(date -u +%T)]"; save; stop_pod ) &
log "waiting for provisioning"
for i in $(seq 1 1080); do [ -f "$R/.provisioned" ] && break; pgrep -f "bash b2_stage.sh" >/dev/null || break; sleep 10; done
[ -f "$R/.provisioned" ] || finish "provisioning did not complete"
pkill -f "bash b2_stage.sh"; sleep 2; pkill -f "bench.matrix" 2>/dev/null; sleep 2
( while sleep 600; do save; done ) >/dev/null 2>&1 &
kill_engines() { pkill -f 'vllm.entrypoints|bench.engines.swap_proxy' 2>/dev/null; sleep 5; }
cd "$R"; source env.sh; export HF_HUB_OFFLINE=1
cp "$W/b2_summary.py" "$W/b2_make_main.py" scripts/b2/; cp "$W"/b2-rehearsal*.yaml matrices/
run() { # matrix passes
  for pass in $(seq 1 "$2"); do
    kill_engines
    log "matrix $1 pass $pass"
    .venv-bench/bin/python -u -m bench.matrix "matrices/$1.yaml" > "$W/matrix_$1_$pass.log" 2>&1; rc=$?
    log "matrix $1 pass $pass exit $rc: $(grep -cE '^=== cell' "$W/matrix_$1_$pass.log") cells started"
    save; grep "SUMMARY $1 " "$W/summary.txt" 2>/dev/null | tail -n 12
    [ "$rc" = 4 ] && finish "adapter assertion failed in $1"
  done
}
mps_on() { kill_engines; nvidia-cuda-mps-control -d >/dev/null 2>&1; sleep 3; pgrep -f nvidia-cuda-mps-control >/dev/null; }
mps_off() { kill_engines; echo quit | nvidia-cuda-mps-control >/dev/null 2>&1; sleep 4; }
run b2-rehearsal 2
if mps_on; then log "MPS daemon up"; run b2-rehearsal-mps 2; log "MPS clients seen: $(grep -ci 'new client' /var/log/nvidia-mps/control.log 2>/dev/null)"; mps_off; MPS_OK=1; else log "MPS daemon did not start"; MPS_OK=0; fi
.venv-bench/bin/python scripts/b2/b2_make_main.py || finish "main matrix not generated (rehearsal incomplete)"
run b2-main 2
if [ "$MPS_OK" = 1 ] && mps_on; then run b2-main-mps 2; log "MPS clients seen: $(grep -ci 'new client' /var/log/nvidia-mps/control.log 2>/dev/null)"; mps_off; fi
finish "chain done"
