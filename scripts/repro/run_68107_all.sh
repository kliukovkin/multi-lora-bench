#!/usr/bin/env bash
# Task 0390 (ATLAS): every GPU step of the vLLM #68107 reproduction, in order. Each step is skipped when its result
# exists, so the whole thing can be stopped and run again. Refuses to start a server if > 3000 MiB is in use.
#   source env.sh && bash scripts/repro/run_68107_all.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=.venv-bench/bin/python
L7=(q_proj k_proj v_proj o_proj gate_proj up_proj down_proj)

gpu_free() {
  local used; used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
  if (( used > 3000 )); then
    echo "REFUSED $(date -u +%FT%TZ): GPU has ${used} MiB in use before $1" | tee -a logs/68107-refused.txt
    return 1
  fi
}
done_glob() { compgen -G "$1" >/dev/null; }
rounds() { $PY scripts/repro/vllm_68107_round.py "$@" || { rc=$?; [[ $rc == 3 ]] && exit 3; echo "rounds $* rc=$rc"; }; }

$PY scripts/repro/make_adapter_68107.py
# step 2: #68107 on 0.34.0
rounds --arm A1 --rounds 4
rounds --arm A2 --rounds 2 --extra=--lora-target-modules "${L7[@]/#/--extra=}"
rounds --arm A3 --rounds 1 --gen-model base
# step 4: O3 on 0.34.0 (first run of each decides; -2 runs are repeats)
corr() {  # tag, then check args
  local tag=$1; shift
  if done_glob "results/*_vllm_${tag}/verdict.json"; then echo "$tag: done, skipped"; return; fi
  gpu_free "$tag" || exit 3
  $PY -m bench.correctness.check --engine vllm --tag "$tag" "$@" 2>&1 | tail -15
}
NOLM=(--engine-arg=--lora-target-modules "${L7[@]/#/--engine-arg=}")
corr corr-o3-default
corr corr-o3-nolmhead "${NOLM[@]}"
corr corr-o3-batchinv --env VLLM_BATCH_INVARIANT=1
corr corr-o3-default-2
corr corr-o3-nolmhead-2 "${NOLM[@]}"
# step 3: 0.35.0
rounds --arm B1 --rounds 2 --venv .venv-vllm-0.35
rounds --arm B2 --rounds 1 --venv .venv-vllm-0.35 --extra=--enable-lora-embedding-modules
# step 1: metrics cardinality on 0.35.0
if ! done_glob "results/*_vllm_repro-metrics-cardinality-0.35/repro.json"; then
  gpu_free metrics || exit 3
  $PY scripts/repro/vllm_metrics_cardinality.py --minutes 10 --engine-venv .venv-vllm-0.35 2>&1 | tail -30
fi
echo ALL_DONE
