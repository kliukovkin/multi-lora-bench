#!/usr/bin/env bash
W=/workspace/b1load; B=/root/S-LoRA/benchmarks; export HF_HOME=/root/hf
exec > >(tee -a "$W/extra.log") 2>&1
( sleep 3000; runpodctl stop pod "$RUNPOD_POD_ID" ) >/dev/null 2>&1 &
echo "== extra start $(date -u +%FT%TZ) $(nvidia-smi --query-gpu=name --format=csv,noheader)"
pip install -q uv
[ -d /root/S-LoRA ] || git clone -q https://github.com/S-LoRA/S-LoRA.git /root/S-LoRA
cd /root/S-LoRA && git checkout -q c1ddf488781ea7f551cd0bb07bfd097124c93411
cp "$W/run_cell.py" "$B/"
if ! ss -ltnp | grep ':8888 ' | grep -q nginx && ss -ltnp | grep ':8001 ' | grep -q nginx; then nginx -s stop 2>/dev/null || pkill nginx; sleep 2; fi
uv venv -q --python 3.10 /root/venv; . /root/venv/bin/activate
uv pip install -q "vllm==0.2.5" torch==2.1.2 xformers==0.0.23.post1 transformers==4.36.2 "numpy<2" hf_transfer requests aiohttp psutil tqdm || echo INSTALL_FAILED
python -c "import vllm,torch;print('IMPORT_OK vllm',vllm.__version__,'torch',torch.__version__)" 2>&1 | tail -n 1
python -c "import vllm" 2>/dev/null || { echo SKIP; runpodctl stop pod "$RUNPOD_POD_ID"; exit 1; }
nvidia-cuda-mps-control -d >/dev/null 2>&1; sleep 3
cd $B
sed 's/request_latency {request_latency:.2f} s,/request_latency {request_latency:.2f} s, out_chars {len(output)}/' run_exp.py > run_exp_len.py
echo "LEN_PATCH $(diff run_exp.py run_exp_len.py | grep -c '^>')"
L=$W/launch_x025_n2_len.log
nohup python launch_server.py --device a100-80 --model-setting S2 --backend vllm-packed --num-adapter 2 > $L 2>&1 &
for i in $(seq 1 120); do [ $(grep -c "Uvicorn running" $L) -ge 2 ] && break; sleep 10; done; sleep 10
echo "LAUNCH blocks $(grep -o '# GPU blocks: [0-9]*' $L | awk '{print $4}' | tr '\n' ' ') serving $(grep -c 'Uvicorn running' $L)"
python run_cell.py --client run_exp_len --num-adapters 2 --duration 300 --seed 42 --deadline 900 --tag x025_n2_s42_len --out $W/cells.jsonl > $W/cell_x025_n2_s42_len.log 2>&1
grep '^CELL' $W/cell_x025_n2_s42_len.log
pkill -f launch_server.py; pkill -f vllm.entrypoints
python $W/perport2.py
echo "== extra done $(date -u +%FT%TZ)"
runpodctl stop pod "$RUNPOD_POD_ID"
