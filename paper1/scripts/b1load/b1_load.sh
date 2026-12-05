#!/usr/bin/env bash
# B1 load cells: S-LoRA's unmodified "vllm-packed" launcher + its own client and request
# generator on A100 80GB, vLLM 0.2.4 vs 0.2.5. MPS daemon on, as in the artifact's script.
set -uo pipefail
W=/workspace/b1load; mkdir -p "$W"; cd "$W"
export HF_HOME=/root/hf
exec > >(tee -a "$W/load.log") 2>&1
( sleep 16200; runpodctl stop pod "${RUNPOD_POD_ID:-none}" ) >/dev/null 2>&1 &
echo "== start $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
pip install -q uv
SLORA=c1ddf488781ea7f551cd0bb07bfd097124c93411
[ -d /root/S-LoRA ] || git clone -q https://github.com/S-LoRA/S-LoRA.git /root/S-LoRA
cd /root/S-LoRA && git checkout -q $SLORA && echo "SLORA_COMMIT $(git rev-parse HEAD)"
B=/root/S-LoRA/benchmarks
cp "$W/run_cell.py" "$B/run_cell.py"
sed "s/'max_tokens': output_len,/'max_tokens': output_len, 'stream': True,/" "$B/run_exp.py" > "$B/run_exp_stream.py"
echo "STREAM_PATCH_LINES $(diff "$B/run_exp.py" "$B/run_exp_stream.py" | grep -c '^>')"
[ "$(diff "$B/run_exp.py" "$B/run_exp_stream.py" | grep -c '^>')" = 1 ] || { echo "STREAM_PATCH_FAILED"; rm -f "$B/run_exp_stream.py"; }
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
mps_on()  { pgrep -f nvidia-cuda-mps-control >/dev/null || { nvidia-cuda-mps-control -d >/dev/null 2>&1; sleep 3; }; }
mps_off() { pgrep -f nvidia-cuda-mps-control >/dev/null && { echo quit | nvidia-cuda-mps-control; sleep 4; }; }

cell() { # tag N ratio_arg duration seed client
  local tag=$1 N=$2 R=$3 D=$4 S=$5 C=$6 L="$W/launch_$1.log"
  killall_workers
  cd "$B"
  echo "CELL_START $tag elapsed_s:$SECONDS"
  nohup python launch_server.py --device a100-80 --model-setting S2 --backend vllm-packed --num-adapter $N $R > "$L" 2>&1 &
  for i in $(seq 1 ${7:-42}); do
    u=$(grep -c "Uvicorn running" "$L" 2>/dev/null); e=$(grep -c "No available memory" "$L" 2>/dev/null)
    [ $((u)) -ge $N ] && break
    [ $((u + e / 2)) -ge $N ] && break
    sleep 10
  done
  sleep 10
  local U=$(grep -c "Uvicorn running" "$L")
  echo "LAUNCH $tag N:$N blocks: $(grep -o '# GPU blocks: [0-9]*' "$L" | awk '{print $4}' | tr '\n' ' ') serving: $U mps: $(pgrep -f nvidia-cuda-mps-control >/dev/null && echo on || echo off) gpu_used: $(gpu_used)"
  if [ "$U" -ge 1 ]; then
    timeout $((D * 3 + 900)) python run_cell.py --client $C --num-adapters $N --duration $D --seed $S --deadline $((D + 600)) --tag $tag --out "$W/cells.jsonl" > "$W/cell_$tag.log" 2>&1
    echo "EXIT $tag $? $(grep '^CELL' "$W/cell_$tag.log" | tail -n 1)"
  else
    echo "EXIT $tag not_run no worker serving"
  fi
  killall_workers
  cd "$W"
}

for V in 0.2.4 0.2.5; do
  echo "== vllm $V $(date -u +%FT%TZ)"
  killall_workers; mps_off
  rm -rf /root/venv; uv cache clean -q
  uv venv -q --python 3.10 /root/venv; . /root/venv/bin/activate
  case "$V" in
    0.2.4) EXTRA='torch==2.1.1 xformers==0.0.23 transformers==4.35.2' ;;
    0.2.5) EXTRA='torch==2.1.2 xformers==0.0.23.post1 transformers==4.36.2' ;;
  esac
  uv pip install -q "vllm==$V" $EXTRA "numpy<2" hf_transfer requests aiohttp psutil tqdm || echo "INSTALL_FAILED $V"
  uv cache clean -q
  python -c "import vllm,torch;print('IMPORT_OK vllm',vllm.__version__,'torch',torch.__version__)" 2>&1 | tail -n 1
  python -c "import vllm" 2>/dev/null || { echo "SKIP $V import failed"; deactivate; continue; }
  uv pip freeze > "$W/freeze_$V.txt"
  mps_on; echo "MPS $(pgrep -f nvidia-cuda-mps-control >/dev/null && echo up || echo down)"
  if [ "$V" = 0.2.4 ]; then
    cell "v024_n1_s42" 1 "" 300 42 run_exp 150
    cell "v024_n2_s42" 2 "" 300 42 run_exp
    cell "v024_n4_s42" 4 "--vllm-mem-ratio 0.92" 300 42 run_exp
    cell "v024_n5_s42" 5 "--vllm-mem-ratio 0.92" 120 42 run_exp
    cell "v024_n2_s42_stream" 2 "" 300 42 run_exp_stream
    cell "v024_n1_s42_stream" 1 "" 300 42 run_exp_stream
    cell "v024_n2_s43" 2 "" 300 43 run_exp
    cell "v024_n2_s44" 2 "" 300 44 run_exp
    mps_off
    cell "v024_n2_s42_nomps" 2 "" 300 42 run_exp
  else
    cell "v025_n1_s42" 1 "" 300 42 run_exp
    cell "v025_n2_s42" 2 "" 300 42 run_exp
    cell "v025_n2_s43" 2 "" 300 43 run_exp
    cell "v025_n4_s42" 4 "--vllm-mem-ratio 0.92" 300 42 run_exp
  fi
  mps_off
  deactivate
done
echo "== done $(date -u +%FT%TZ)"
touch "$W/DONE_LOAD"
runpodctl stop pod "${RUNPOD_POD_ID:-none}"
