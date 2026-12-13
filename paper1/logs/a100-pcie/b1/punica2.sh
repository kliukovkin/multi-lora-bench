#!/usr/bin/env bash
# Paper 1, B1 extra (council 2026-12-05): Punica's vllm_backbone baseline at the artifact sweep's batch size and
# maximum length (batch 32, maxlen 2048; 4 batches instead of 32), as published and with a skip-ahead admission rule.
set -uo pipefail
W=/workspace/b1; mkdir -p "$W"; cd "$W"
export HF_HOME=/root/hf
exec > >(tee -a "$W/punica2.log") 2>&1
( sleep 18000; runpodctl stop pod "${RUNPOD_POD_ID:-none}" ) >/dev/null 2>&1 &
echo "== start $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
[ -f "$W/punica_skip_patch.py" ] || { echo "ABORT no patch file"; runpodctl stop pod "${RUNPOD_POD_ID:-none}"; exit 1; }
pip install -q uv
PUNICA=591b59899f0a20760821785d06b331c8a2e5cb86
rm -rf /root/punica; git clone -q https://github.com/punica-ai/punica.git /root/punica
cd /root/punica && git checkout -q $PUNICA || { echo "ABORT clone failed"; runpodctl stop pod "${RUNPOD_POD_ID:-none}"; exit 1; }
echo "PUNICA_COMMIT $(git rev-parse HEAD)"
rm -rf /root/venv; uv venv -q --python 3.10 /root/venv; . /root/venv/bin/activate
uv pip install -q "vllm==0.2.4" torch==2.1.1 xformers==0.0.23 transformers==4.35.2 "numpy<2" hf_transfer requests aiohttp psutil scipy pytz tqdm || echo "INSTALL_FAILED"
python -c "import vllm,torch;print('IMPORT_OK vllm',vllm.__version__,'torch',torch.__version__)" 2>&1 | tail -n 1
python -c "import vllm" 2>/dev/null || { echo "ABORT import failed"; runpodctl stop pod "${RUNPOD_POD_ID:-none}"; exit 1; }
sed -i 's#decapoda-research/llama-13b-hf#huggyllama/llama-13b#' benchmarks/bench_textgen_lora.py
git diff --stat | tail -n 1
python "$W/punica_skip_patch.py" || { echo "ABORT patch failed"; runpodctl stop pod "${RUNPOD_POD_ID:-none}"; exit 1; }
diff benchmarks/bench_textgen_lora.py benchmarks/bench_textgen_lora_skip.py | grep -c '^[<>]' | sed 's/^/SKIP_DIFF_LINES /'
run() { # module popularity rep
  local M=$1 P=$2 T="$1_$(echo $2 | tr -d ':.')_$3"
  grep -q "^PUNICA2 $T exit:0 " "$W/punica2.log" && { echo "SKIP $T"; return; }
  timeout 4500 python -m benchmarks.$M --system vllm_backbone --model 7b --lora-popularity $P --batch-size 32 --num-batches 4 --maxlen 2048 --save-to "$W/punica2_runs.jsonl" > "$W/punica2_$T.log" 2>&1
  echo "PUNICA2 $T exit:$? $(grep -E 'num_lora_models|throughput|duration' "$W/punica2_$T.log" | tr '\n' ' ' | cut -c1-300)"
}
for REP in 1 2 3; do
  run bench_textgen_lora bmm $REP
  run bench_textgen_lora_skip bmm $REP
  for P in zipf:1.5 uniform; do
    run bench_textgen_lora_skip $P $REP
    [ $REP = 1 ] && run bench_textgen_lora $P $REP
  done
done
echo "== done $(date -u +%FT%TZ)"
touch "$W/DONE_PUNICA2"
runpodctl stop pod "${RUNPOD_POD_ID:-none}"
