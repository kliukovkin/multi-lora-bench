#!/usr/bin/env bash
# Runs the Punica extra cells, then the S-LoRA repeats, on one pod; stops the pod at the end.
set -uo pipefail
( sleep 28800; runpodctl stop pod "${RUNPOD_POD_ID:-none}" ) >/dev/null 2>&1 &
mkdir -p /workspace/b1load
cp /workspace/b1/run_cell.py /workspace/b1/b1_stream2.sh /workspace/b1load/
sed 's/runpodctl stop pod/echo skip-stop/' /workspace/b1/punica2.sh > /workspace/b1/punica2_nostop.sh
bash /workspace/b1/punica2_nostop.sh > /workspace/b1/chain_punica.out 2>&1
pkill -f "sleep 18000" 2>/dev/null
bash /workspace/b1load/b1_stream2.sh > /workspace/b1load/chain_stream.out 2>&1
runpodctl stop pod "${RUNPOD_POD_ID:-none}"
