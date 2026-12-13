#!/usr/bin/env bash
# B1 version sweep: KV-cache blocks per worker under S-LoRA's unmodified "vllm-packed"
# launcher, for several vLLM releases. One venv at a time (disk is small).
set -uo pipefail
W=/workspace/b1; cd "$W"
exec > >(tee -a "$W/sweep.log") 2>&1
( sleep 7200; runpodctl stop pod "${RUNPOD_POD_ID:-none}" ) >/dev/null 2>&1 &
pip install -q uv
echo "== sweep start $(date -u +%FT%TZ)"
for V in 0.2.1.post1 0.2.4 0.2.5 0.2.7; do
  echo "== version $V $(date -u +%FT%TZ)"
  pkill -f launch_server.py; pkill -f vllm.entrypoints; sleep 5
  rm -rf "$W/venv-sweep"; uv cache clean -q
  uv venv -q --python 3.10 "$W/venv-sweep"
  . "$W/venv-sweep/bin/activate"
  case "$V" in
    0.2.1.post1) EXTRA='torch==2.0.1 xformers==0.0.22' ;;
    0.2.4)       EXTRA='torch==2.1.1 xformers==0.0.23' ;;
    0.2.5)       EXTRA='torch==2.1.2 xformers==0.0.23.post1' ;;
    *)           EXTRA='torch==2.1.2 xformers==0.0.23.post1' ;;
  esac
  TF=4.35.2; case "$V" in 0.2.5|0.2.7) TF=4.36.2;; esac
  uv pip install -q "vllm==$V" $EXTRA "transformers==$TF" "numpy<2" hf_transfer requests aiohttp || echo "INSTALL_FAILED $V"
  python -c "import vllm,torch;print('IMPORT_OK vllm',vllm.__version__,'torch',torch.__version__)" 2>&1 | tail -n 1
  cd "$W/S-LoRA/benchmarks"
  L="$W/sweep_launch_$V.log"
  nohup python launch_server.py --device a10g --model-setting S2 --backend vllm-packed --num-adapter 3 > "$L" 2>&1 &
  for i in $(seq 1 30); do
    n=$(grep -c "GPU blocks" "$L" 2>/dev/null); e=$(grep -c "No available memory" "$L" 2>/dev/null)
    [ $((n)) -ge 3 ] && break
    sleep 10
  done
  sleep 20
  echo "RESULT $V blocks: $(grep -o '# GPU blocks: [0-9]*' "$L" | tr '\n' ';') no_memory_errors: $(grep -c 'No available memory' "$L")"
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ';'; echo
  pkill -f launch_server.py; pkill -f vllm.entrypoints; sleep 5
  deactivate; cd "$W"
done
echo "== sweep done $(date -u +%FT%TZ)"
touch "$W/DONE_SWEEP"
