#!/usr/bin/env bash
# Paper 1, stage B2: provision the harness on a fresh RunPod A100 80 GB pod and run a matrix list.
# Usage: bash b2_stage.sh "<matrix> ..." "<matrix-under-mps> ..." [limit_s]; heavy files live on the local disk.
set -uo pipefail
W=/workspace/b2; mkdir -p "$W"; cd "$W"
exec > >(tee -a "$W/stage.log") 2>&1
MAIN="${1:-b2-rehearsal}"; MPS="${2:-b2-rehearsal-mps}"; LIMIT_S="${3:-18000}"
R=/root/mlb
log() { echo "[b2 $(date -u +%T) +${SECONDS}s] $*"; }
stop_pod() { runpodctl stop pod "${RUNPOD_POD_ID:-none}"; }
save() {
  [ -d "$R/results" ] || return 0
  ( cd "$R"
    cp matrices/*.events.jsonl SOURCE_COMMIT "$W/" 2>/dev/null
    tar czf "$W/results_small.tgz.tmp" --exclude='*.jsonl' --exclude='*.log' results 2>/dev/null && mv "$W/results_small.tgz.tmp" "$W/results_small.tgz"
    tar czf "$W/results_full.tgz.tmp" results 2>/dev/null && mv "$W/results_full.tgz.tmp" "$W/results_full.tgz"
    [ -x .venv-bench/bin/python ] && .venv-bench/bin/python scripts/b2/b2_summary.py $MAIN $MPS > "$W/summary.txt.tmp" 2>&1 && mv "$W/summary.txt.tmp" "$W/summary.txt" )
}
finish() { log "FINISH $1"; save; cat "$W/summary.txt" 2>/dev/null; touch "$W/DONE_STAGE"; stop_pod; exit 0; }
command -v runpodctl >/dev/null && [ -n "${RUNPOD_POD_ID:-}" ] || { log "ABORT: runpodctl or RUNPOD_POD_ID missing; not starting"; exit 1; }
( sleep "$LIMIT_S"; echo "[b2 WATCHDOG $(date -u +%T)]"; save; stop_pod ) &
( while sleep 600; do save; done ) >/dev/null 2>&1 &
kill_engines() { pkill -f 'vllm.entrypoints|bench.engines.swap_proxy' 2>/dev/null; sleep 5; }
log "start; gpu $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader); cuda $(nvidia-smi | grep -oP 'CUDA Version: \K[0-9.]+'); disk $(df -h / | tail -1 | awk '{print $4}') free"
if [ ! -f "$R/.provisioned" ]; then
  mkdir -p "$R"; tar xzf "$W/core.tgz" -C "$R" || finish "untar failed"
  cd "$R"; mkdir -p results matrices scripts/b2
  cp "$W"/b2-*.yaml matrices/; cp "$W/b2_summary.py" scripts/b2/
  need=(); for p in gcc git curl; do command -v $p >/dev/null || need+=("$p"); done
  if [ ${#need[@]} -gt 0 ]; then apt-get update -y >/dev/null 2>&1; apt-get install -y build-essential git curl >/dev/null 2>&1; fi
  log "gcc: $(gcc --version 2>/dev/null | head -n 1); git: $(git --version 2>/dev/null)"
  command -v uv >/dev/null || pip install -q uv 2>/dev/null || pip install -q --break-system-packages uv || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
  command -v uv >/dev/null || finish "uv install failed"
  source env.sh; export HF_HUB_OFFLINE=0 HF_HUB_ENABLE_HF_TRANSFER=0
  uv python install -q 3.12; PY="$(uv python find --managed-python 3.12)"
  uv venv -q --python "$PY" .venv-vllm
  uv pip install -q --python .venv-vllm/bin/python --torch-backend=auto -r env/vllm.lock.txt \
    || { log "vllm lock install failed; installing by top-level pins"; uv pip install -q --python .venv-vllm/bin/python --torch-backend=auto "vllm==0.34.0" "peft==0.22.0" "cuda-toolkit[nvcc]==13.2.1" || finish "vllm install failed"; }
  uv venv -q --python "$PY" .venv-bench
  uv pip install -q --python .venv-bench/bin/python --torch-backend=auto -r env/bench.lock.txt \
    || { log "bench lock install failed; installing by top-level pins"; uv pip install -q --python .venv-bench/bin/python --torch-backend=auto "torch==2.14.0" "transformers==5.22.2" "peft==0.22.0" "safetensors==0.8.0" aiohttp numpy pytest accelerate nvidia-ml-py pyyaml || finish "bench install failed"; }
  log "vllm $(.venv-vllm/bin/python -c 'import vllm,torch;print(vllm.__version__, torch.__version__, torch.cuda.is_available())' 2>&1 | tail -n 1)"
  .venv-vllm/bin/python -c 'import vllm,torch,sys;sys.exit(not torch.cuda.is_available())' 2>/dev/null || finish "vllm import failed or CUDA unavailable to torch"
  log "model download"
  .venv-bench/bin/hf download Qwen/Qwen3-8B --exclude "*.pth" > "$W/hf_download.log" 2>&1 || finish "model download failed"
  log "adapters (r16, 128)"
  D=adapters/qwen_qwen3-8b-r16-all-128
  .venv-bench/bin/python scripts/make_synthetic_adapters.py --base-model Qwen/Qwen3-8B -n 128 --rank 16 --targets all-linear \
    --dtype float32 --seed 16000 --prefix a --out-dir "$D" > "$W/make_adapters.log" 2>&1 || finish "adapter generation failed"
  log "merged checkpoints (2 adapters + base)"
  .venv-bench/bin/python scripts/make_merged.py "$D" --n 2 --workers 2 > "$W/make_merged.log" 2>&1 || finish "make_merged failed"
  export HF_HUB_OFFLINE=1
  log "unit tests: $(timeout 600 .venv-bench/bin/python -m pytest -q 2>&1 | tail -n 1)"
  log "disk after provisioning: $(du -sh "$R" | cut -f1); free $(df -h / | tail -1 | awk '{print $4}')"
  touch "$R/.provisioned"
fi
cd "$R"; source env.sh
cp "$W"/b2-*.yaml matrices/ 2>/dev/null
for m in $MAIN; do
  for pass in 1 2; do
    kill_engines
    log "matrix $m pass $pass"
    .venv-bench/bin/python -u -m bench.matrix "matrices/$m.yaml" > "$W/matrix_${m}_$pass.log" 2>&1; rc=$?
    log "matrix $m pass $pass exit $rc: $(grep -cE '^=== cell' "$W/matrix_${m}_$pass.log") cells started"
    save; cat "$W/summary.txt" 2>/dev/null
    [ "$rc" = 4 ] && finish "adapter assertion failed in $m"
  done
done
if [ -n "$MPS" ]; then
  kill_engines
  nvidia-cuda-mps-control -d >/dev/null 2>&1; sleep 3
  if pgrep -x nvidia-cuda-mps >/dev/null || pgrep -f nvidia-cuda-mps-control >/dev/null; then
    log "MPS daemon up"
    for m in $MPS; do
      for pass in 1 2; do
        kill_engines
        log "matrix $m (MPS) pass $pass"
        .venv-bench/bin/python -u -m bench.matrix "matrices/$m.yaml" > "$W/matrix_${m}_$pass.log" 2>&1; rc=$?
        log "matrix $m pass $pass exit $rc; MPS clients seen so far: $(grep -ci 'new client' /var/log/nvidia-mps/control.log 2>/dev/null)"
        save; cat "$W/summary.txt" 2>/dev/null
      done
    done
    echo quit | nvidia-cuda-mps-control; sleep 3
  else
    log "MPS daemon did not start; MPS matrices skipped"
  fi
fi
finish "all matrices done"
