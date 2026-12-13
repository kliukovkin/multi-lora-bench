#!/usr/bin/env bash
# B1 on A100 80GB: (1) S-LoRA unmodified "vllm-packed" launcher with the artifact's own
# worker counts and memory ratios on vLLM 0.2.5 and 0.2.4; (2) Punica vllm_backbone baseline.
set -uo pipefail
W=/workspace/b1; mkdir -p "$W"; cd "$W"
export HF_HOME=/root/hf  # local disk: the pod volume is a slow network filesystem
exec > >(tee -a "$W/a100.log") 2>&1
( sleep 12600; runpodctl stop pod "${RUNPOD_POD_ID:-none}" ) >/dev/null 2>&1 &
echo "== start $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
pip install -q uv
curl -sL -m 10 -o /dev/null -w 'HF_SPEED_BYTES_PER_S %{speed_download}\n' https://huggingface.co/huggyllama/llama-7b/resolve/main/model-00002-of-00002.safetensors
SLORA=c1ddf488781ea7f551cd0bb07bfd097124c93411
PUNICA=591b59899f0a20760821785d06b331c8a2e5cb86
[ -d S-LoRA ] || git clone -q https://github.com/S-LoRA/S-LoRA.git
( cd S-LoRA && git checkout -q $SLORA && echo "SLORA_COMMIT $(git rev-parse HEAD)" )
[ -d punica ] || git clone -q https://github.com/punica-ai/punica.git
( cd punica && git checkout -q $PUNICA && echo "PUNICA_COMMIT $(git rev-parse HEAD)" )

# Port 8001 on RunPod images is held by nginx. Free it only if Jupyter does not go through nginx.
ss -ltnp 2>/dev/null | grep -E ':(8001|8888) ' | sed 's/users:/ /' | awk '{print "LISTEN",$4,$NF}'
command -v ss >/dev/null || echo "NO_SS_TOOL"
if ! ss -ltnp | grep ':8888 ' | grep -q nginx && ss -ltnp | grep ':8001 ' | grep -q nginx; then
  nginx -s stop 2>/dev/null || pkill nginx; sleep 2
fi
ss -ltnp | grep -q ':8001 ' && echo "PORT8001 busy" || echo "PORT8001 free"

gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1; }
killall_workers() {
  pkill -f launch_server.py; pkill -f vllm.entrypoints; sleep 8
  for i in $(seq 1 12); do
    [ "$(gpu_used)" -lt 1500 ] && return 0
    [ $i -ge 4 ] && { pkill -9 -f vllm.entrypoints; }
    sleep 5
  done
  echo "WARN gpu not released: $(gpu_used) MiB"
}

launch() { # tag N ratio_arg
  local tag=$1 N=$2 R=$3 L="$W/a100_launch_$1.log"
  killall_workers
  local IDLE=$(gpu_used)
  cd "$W/S-LoRA/benchmarks"
  nohup python launch_server.py --device a100-80 --model-setting S2 --backend vllm-packed --num-adapter $N $R > "$L" 2>&1 &
  local cap=${4:-420}
  for i in $(seq 1 $((cap/10))); do
    n=$(grep -c "GPU blocks" "$L" 2>/dev/null)
    [ $((n)) -ge $N ] && break
    sleep 10
  done
  sleep 40
  echo "RESULT $tag N:$N ratio:[${R:-default 0.95}] blocks: $(grep -o '# GPU blocks: [0-9]*' "$L" | awk '{print $4}' | tr '\n' ' ') nomem: $(grep -c 'No available memory' "$L") serving: $(grep -c 'Uvicorn running' "$L") binderr: $(grep -c 'address already in use' "$L") gpu_mib: $(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | tr '\n' ' ') gpu_total_used: $(gpu_used) idle_before: $IDLE"
  pgrep -f nvidia-cuda-mps-control >/dev/null && echo "MPS servers during run: $(echo get_server_list | nvidia-cuda-mps-control 2>&1 | tr '\n' ' ')"
  killall_workers
  cd "$W"
}

for V in 0.2.5 0.2.4; do
  echo "== vllm $V $(date -u +%FT%TZ)"
  killall_workers
  rm -rf /root/venv; uv cache clean -q
  uv venv -q --python 3.10 /root/venv; . /root/venv/bin/activate
  case "$V" in
    0.2.4) EXTRA='torch==2.1.1 xformers==0.0.23 transformers==4.35.2' ;;
    0.2.5) EXTRA='torch==2.1.2 xformers==0.0.23.post1 transformers==4.36.2' ;;
  esac
  uv pip install -q "vllm==$V" $EXTRA "numpy<2" hf_transfer requests aiohttp psutil scipy pytz tqdm || echo "INSTALL_FAILED $V"
  uv cache clean -q
  python -c "import vllm,torch;print('IMPORT_OK vllm',vllm.__version__,'torch',torch.__version__)" 2>&1 | tail -n 1
  python -c "import vllm" 2>/dev/null || { echo "SKIP $V import failed"; deactivate; continue; }
  uv pip freeze > "$W/a100_freeze_$V.txt"
  launch "v${V}_n1" 1 "" 1500
  launch "v${V}_n2" 2 ""
  launch "v${V}_n4" 4 "--vllm-mem-ratio 0.92"
  launch "v${V}_n5" 5 "--vllm-mem-ratio 0.92"
  # same as the artifact script: MPS daemon first
  nvidia-cuda-mps-control -d 2>&1 | tail -n 1; sleep 3
  if pgrep -f nvidia-cuda-mps-control >/dev/null; then
    echo "MPS daemon up"
    launch "v${V}_n4_mps" 4 "--vllm-mem-ratio 0.92"
    echo quit | nvidia-cuda-mps-control; sleep 3
  else
    echo "MPS daemon did not start"
  fi
  [ "$V" = 0.2.5 ] && deactivate
done

echo "== punica (venv vllm 0.2.4) $(date -u +%FT%TZ)"
cd "$W/punica"
python -c "import vllm" 2>/dev/null || { echo "PUNICA_SKIP no vllm"; touch "$W/DONE_A100"; runpodctl stop pod "${RUNPOD_POD_ID:-none}"; exit 1; }
m0() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1; }
du -sh "$HF_HOME" 2>/dev/null | awk '{print "HF_CACHE_BEFORE",$1}'
echo "-- as published"
timeout 300 python -m benchmarks.bench_textgen_lora --system vllm_backbone --model 7b --lora-popularity uniform --batch-size 16 --num-batches 1 --maxlen 256 --save-to "$W/punica_asis.jsonl" > "$W/punica_asis.log" 2>&1
echo "PUNICA_ASIS exit:$? last: $(grep -v '^\s*$' "$W/punica_asis.log" | tail -n 1 | cut -c1-300)"
sed -i 's#decapoda-research/llama-13b-hf#huggyllama/llama-13b#' benchmarks/bench_textgen_lora.py
git diff --stat | tail -n 1
for P in bmm uniform zipf:1.5 bgmv; do
  T=$(echo $P | tr -d ':.')
  timeout 1500 python -m benchmarks.bench_textgen_lora --system vllm_backbone --model 7b --lora-popularity $P --batch-size 16 --num-batches 4 --maxlen 512 --save-to "$W/punica_runs.jsonl" > "$W/punica_$T.log" 2>&1 &
  PID=$!; M=0
  while kill -0 $PID 2>/dev/null; do
    m=$(m0)
    [ "${m:-0}" -gt "$M" ] 2>/dev/null && M=$m
    sleep 5
  done
  wait $PID
  echo "PUNICA $P exit:$? gpu_peak_mib: $M $(grep -E 'num_lora_models|throughput' "$W/punica_$T.log" | tr '\n' ' ')"
done
echo "HF_CACHE_MODELS $(ls "$HF_HOME/hub" 2>/dev/null | tr '\n' ' ')"
echo "LLAMA13B_FILES $(find "$HF_HOME/hub/models--huggyllama--llama-13b" -type l 2>/dev/null | xargs -n1 basename 2>/dev/null | tr '\n' ' ')"
echo "LLAMA13B_SIZE $(du -shL "$HF_HOME/hub/models--huggyllama--llama-13b" 2>/dev/null | awk '{print $1}')"
echo "== done $(date -u +%FT%TZ)"
touch "$W/DONE_A100"
runpodctl stop pod "${RUNPOD_POD_ID:-none}"
