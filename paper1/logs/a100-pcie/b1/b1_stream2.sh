#!/usr/bin/env bash
# Paper 1, B1 extra cells (council 2026-12-05): repeats of the S-LoRA vllm-packed baseline with the artifact's
# client (non-streaming) and the one-line streaming variant, 3 seeds, 1/2/4/5 workers, vLLM 0.2.4, MPS on;
# plus two more seeds without MPS at 2 workers.
set -uo pipefail
W=/workspace/b1load; mkdir -p "$W"; cd "$W"
export HF_HOME=/root/hf
exec > >(tee -a "$W/stream2.log") 2>&1
( sleep 21600; runpodctl stop pod "${RUNPOD_POD_ID:-none}" ) >/dev/null 2>&1 &
echo "== start $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
[ -f "$W/run_cell.py" ] || { echo "ABORT no run_cell.py"; runpodctl stop pod "${RUNPOD_POD_ID:-none}"; exit 1; }
pip install -q uv
SLORA=c1ddf488781ea7f551cd0bb07bfd097124c93411
[ -d /root/S-LoRA ] || git clone -q https://github.com/S-LoRA/S-LoRA.git /root/S-LoRA
cd /root/S-LoRA && git checkout -q $SLORA || { echo "ABORT clone failed"; runpodctl stop pod "${RUNPOD_POD_ID:-none}"; exit 1; }
echo "SLORA_COMMIT $(git rev-parse HEAD)"
B=/root/S-LoRA/benchmarks
cp "$W/run_cell.py" "$B/run_cell.py"
sed "s/'max_tokens': output_len,/'max_tokens': output_len, 'stream': True,/" "$B/run_exp.py" > "$B/run_exp_stream.py"
[ "$(diff "$B/run_exp.py" "$B/run_exp_stream.py" | grep -c '^>')" = 1 ] || { echo "STREAM_PATCH_FAILED"; runpodctl stop pod "${RUNPOD_POD_ID:-none}"; exit 1; }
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
cell() { # tag N ratio_arg duration seed client [launch_wait_iters]
  local tag=$1 N=$2 R=$3 D=$4 S=$5 C=$6 L="$W/launch_$1.log"
  grep -q "\"tag\": \"$tag\"" "$W/cells.jsonl" 2>/dev/null && { echo "SKIP $tag already in cells.jsonl"; return; }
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
  if [ "$U" -ge "$N" ]; then
    timeout $((D * 3 + 900)) python run_cell.py --client $C --num-adapters $N --duration $D --seed $S --deadline $((D + 600)) --tag $tag --out "$W/cells.jsonl" > "$W/cell_$tag.log" 2>&1
    echo "EXIT $tag $? $(grep '^CELL' "$W/cell_$tag.log" | tail -n 1)"
  else
    echo "EXIT $tag not_run workers serving: $U of $N"
  fi
  killall_workers
  cd "$W"
}
killall_workers; mps_off
rm -rf /root/venv; uv venv -q --python 3.10 /root/venv; . /root/venv/bin/activate
uv pip install -q "vllm==0.2.4" torch==2.1.1 xformers==0.0.23 transformers==4.35.2 "numpy<2" hf_transfer requests aiohttp psutil tqdm || echo "INSTALL_FAILED"
uv cache clean -q
python -c "import vllm,torch;print('IMPORT_OK vllm',vllm.__version__,'torch',torch.__version__)" 2>&1 | tail -n 1
python -c "import vllm" 2>/dev/null || { echo "ABORT import failed"; runpodctl stop pod "${RUNPOD_POD_ID:-none}"; exit 1; }
uv pip freeze > "$W/freeze_stream2.txt"
mps_on; echo "MPS $(pgrep -f nvidia-cuda-mps-control >/dev/null && echo up || echo down)"
R4="--vllm-mem-ratio 0.92"
# New tags carry the suffix _x so that nothing from the first run is skipped or overwritten; first cell downloads the model.
for S in 42 43 44; do
  cell "x_n2_s${S}_stream" 2 "" 300 $S run_exp_stream 150
  cell "x_n2_s${S}_plain"  2 "" 300 $S run_exp
  cell "x_n1_s${S}_stream" 1 "" 300 $S run_exp_stream
  cell "x_n1_s${S}_plain"  1 "" 300 $S run_exp
done
cell "x_n4_s42_stream" 4 "$R4" 300 42 run_exp_stream
cell "x_n4_s42_plain"  4 "$R4" 300 42 run_exp
cell "x_n5_s42_stream" 5 "$R4" 120 42 run_exp_stream
cell "x_n5_s42_plain"  5 "$R4" 120 42 run_exp
mps_off
for S in 42 43 44; do
  cell "x_n2_s${S}_plain_nomps"  2 "" 300 $S run_exp
done
echo "== done $(date -u +%FT%TZ)"
touch "$W/DONE_STREAM2"
runpodctl stop pod "${RUNPOD_POD_ID:-none}"
