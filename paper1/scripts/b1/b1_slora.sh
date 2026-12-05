#!/usr/bin/env bash
# B1 identity check: what does S-LoRA's "vllm-packed" baseline launcher actually load?
# Runs on a rented GPU pod. Writes everything to /workspace/b1. No secrets needed.
set -uo pipefail
W=/workspace/b1
mkdir -p "$W"; cd "$W"
exec > >(tee -a "$W/b1_slora.log") 2>&1

# watchdog: stop the pod after 3 hours no matter what
( sleep 10800; runpodctl stop pod "${RUNPOD_POD_ID:-none}" ) >/dev/null 2>&1 &

echo "== start $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python3 --version

# vLLM 0.2.7 pins torch 2.1.2, which has no Python 3.12 wheels: use uv to get Python 3.10
pip install -q uv
[ -d venv-vllm027 ] || uv venv --python 3.10 venv-vllm027
. venv-vllm027/bin/activate
uv pip install -q "vllm==0.2.7" "numpy<2" aiohttp requests
uv pip freeze > "$W/freeze-vllm027.txt"
python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"

[ -d S-LoRA ] || git clone -q https://github.com/S-LoRA/S-LoRA
( cd S-LoRA && echo "S-LoRA commit $(git rev-parse HEAD)" )

cd "$W/S-LoRA/benchmarks"
echo "== launching the artifact's own baseline launcher: vllm-packed, 2 adapters, setting S2"
nohup python launch_server.py --device a10g --model-setting S2 --backend vllm-packed --num-adapter 2 > "$W/launch.log" 2>&1 &

ok=0
for i in $(seq 1 180); do
  ok=0
  for p in 8000 8001; do
    if curl -s -o /dev/null -m 2 "http://127.0.0.1:$p/docs"; then ok=$((ok+1)); fi
  done
  [ "$ok" = 2 ] && break
  sleep 10
done
echo "== servers up: $ok of 2 at $(date -u +%FT%TZ)"

ps -eo pid,args | grep "vllm.entrypoints.api_server" | grep -v grep > "$W/ps.txt"
cat "$W/ps.txt"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv | tee "$W/gpu_apps.csv"

python "$W/identity_check.py"
echo "== done $(date -u +%FT%TZ)"
touch "$W/DONE_SLORA"
