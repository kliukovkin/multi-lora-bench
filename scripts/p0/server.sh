#!/usr/bin/env bash
# Pilot P0 on one Linux box with one NVIDIA GPU (written for Ubuntu Server 26.04, RTX PRO 6000 96 GB; the
# RTX 5080 box works the same way). One command from the repo root:
#
#     bash scripts/p0/server.sh            # setup, then the smoke cells (about 1 h after the downloads)
#     bash scripts/p0/server.sh prepare    # only what needs no GPU (venvs, model, catalogs, tests)
#     bash scripts/p0/server.sh stage1     # the pilot's first stage, about 20 h; resumable, rerun to continue
#     bash scripts/p0/server.sh stage2     # the other two settings, about 40 h
#     bash scripts/p0/server.sh status     # what is done, headline so far
#
# Needs: NVIDIA driver installed (nvidia-smi works), sudo for four apt packages, Internet for the wheels and
# the base model (Qwen/Qwen3-1.7B, not gated, no token). Disk: 170 GiB free (two catalogs 119 GiB, venvs and
# caches about 30 GiB, model 4 GiB, results). Everything stays inside the repo directory.
# The GPU must be free: the script refuses to start an engine run while another process holds GPU memory.
# Steps are idempotent: a finished step is skipped on the next run.
set -euo pipefail
cd "$(dirname "$0")/../.."
STEP="${1:-all}"
MODEL="Qwen/Qwen3-1.7B"
SMALL=adapters/p0-qwen3-1.7b-small-8192
CENSUS=adapters/p0-qwen3-1.7b-census-1024
NEED_GIB=170
log() { echo "[p0 $(date +%T)] $*"; }
PYB=.venv-bench/bin/python

setup() {
  log "1/7 driver"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || { echo "no NVIDIA driver: install it first"; exit 1; }

  log "2/7 disk and memory"
  free_gib=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
  have_gib=$( { du -sBG adapters .cache .venv-* 2>/dev/null || true; } | awk '{s+=$1} END {print s+0}')   # a fresh clone has none of them
  ram_gib=$(awk '/MemTotal/ {printf "%d", $2/1048576}' /proc/meminfo)
  log "free ${free_gib} GiB, already used by this repo ${have_gib} GiB, host memory ${ram_gib} GiB"
  if [ $((free_gib + have_gib)) -lt $NEED_GIB ]; then echo "need ${NEED_GIB} GiB for the pilot"; exit 1; fi
  if [ "$ram_gib" -lt 56 ]; then
    log "NOTE: SGLang holds a whole catalog in host memory (small-8192 is 49 GiB, census-1024 is 70 GiB)."
    log "      Cells that do not fit 75 % of host memory fail with the reason 'unservable'; the rest runs."
  fi

  log "3/7 apt prerequisites (sudo: git, compiler for the engines' JIT, curl)"
  need=(); for p in git build-essential curl ca-certificates; do dpkg -s "$p" >/dev/null 2>&1 || need+=("$p"); done
  if [ ${#need[@]} -gt 0 ]; then
    sudo -n true 2>/dev/null || { echo "missing packages and no sudo for this user: ask an admin to install: ${need[*]}"; exit 4; }
    sudo apt-get update -y && sudo apt-get install -y "${need[@]}"
  fi

  log "4/7 uv and three venvs (vLLM 0.35, SGLang 0.5.23, client)"
  # Everything stays inside this folder: no shell profile edit, no python on the user's PATH.
  export UV_PYTHON_INSTALL_DIR="$PWD/.cache/uv-python"
  if ! command -v uv >/dev/null; then
    export PATH="$PWD/.cache/uv-bin:$PATH"
    [ -x .cache/uv-bin/uv ] || { curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$PWD/.cache/uv-bin" UV_NO_MODIFY_PATH=1 sh; }
  fi
  source env.sh
  export HF_HUB_OFFLINE=0
  uv python install --no-bin 3.12
  PY="$(uv python find --managed-python 3.12)"
  if [ ! -x .venv-vllm-0.35/bin/python ]; then
    uv venv --python "$PY" .venv-vllm-0.35
    uv pip install --python .venv-vllm-0.35/bin/python --torch-backend=auto "vllm==0.35.*" "cuda-toolkit[nvcc]"
    # what this box installed, next to the pinned list (never over it: a changed tracked file blocks the next pull)
    uv pip freeze --python .venv-vllm-0.35/bin/python > env/vllm-0.35.lock.installed.txt
    diff <(sort env/vllm-0.35.lock.txt) <(sort env/vllm-0.35.lock.installed.txt) > /dev/null || log "NOTE: installed packages differ from env/vllm-0.35.lock.txt (see env/vllm-0.35.lock.installed.txt)"
  fi
  if [ ! -x .venv-sglang/bin/python ]; then
    uv venv --python "$PY" .venv-sglang
    uv pip install --python .venv-sglang/bin/python --torch-backend=auto "sglang[all]==0.5.23" "cuda-toolkit[nvcc]==13.2.2"
    uv pip freeze --python .venv-sglang/bin/python > env/sglang.lock.installed.txt
  fi
  if [ ! -x $PYB ]; then
    uv venv --python "$PY" .venv-bench
    uv pip install --python $PYB --torch-backend=auto \
      "torch==2.14.0" "transformers==5.22.2" "peft==0.22.0" "safetensors==0.8.0" aiohttp numpy pytest accelerate nvidia-ml-py
  fi

  log "5/7 base model"
  .venv-bench/bin/hf download "$MODEL" >/dev/null
  CFG=$($PYB -c "from huggingface_hub import hf_hub_download as d; print(d('$MODEL','config.json'))")

  [ "${P0_ENV_ONLY:-0}" = 1 ] && { log "env only: venvs and model are ready"; return 0; }

  log "6/7 adapter catalogs (bf16, generated, no download): small 8,192 x rank 8 and census 1,024"
  [ -f $SMALL/manifest.json ]  || $PYB -m bench.catalog --base-model "$MODEL" --model-config "$CFG" -n 8192 --profile small  --out-dir $SMALL --jobs "${P0_JOBS:-8}"
  [ -f $CENSUS/manifest.json ] || $PYB -m bench.catalog --base-model "$MODEL" --model-config "$CFG" -n 1024 --profile census --out-dir $CENSUS --jobs "${P0_JOBS:-8}"
  du -sh $SMALL $CENSUS
  export HF_HUB_OFFLINE=1

  log "7/7 unit tests"
  $PYB -m pytest -q
}

tables() {
  log "canary reference tables on the real model (fp32 and bf16 passes on the GPU; resumable)"
  source env.sh
  gpu_free
  for c in $SMALL $CENSUS; do
    [ -f $c/canary.json ] || $PYB scripts/p0/canary_reference.py $c --probe-len 1600 --batch 16
  done
}

gpu_free() {
  # P0_SHARED_GPU=1: another model stays loaded on the card (it must stay idle; the foreign-load guard of
  # bench/guard.py then marks a run invalid when the neighbour works during it).
  if [ "${P0_SHARED_GPU:-0}" = 1 ]; then
    export P0_MIN_FREE_GIB="${P0_MIN_FREE_GIB:-20}"      # the driver checks it again before every engine start
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    if [ "$free" -lt $((P0_MIN_FREE_GIB * 1024)) ]; then echo "only ${free} MiB of GPU memory free, ${P0_MIN_FREE_GIB} GiB required next to the other model: stopped"; exit 3; fi
    return 0
  fi
  used=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | wc -l)
  if [ "$used" -gt 0 ]; then
    echo "the GPU is in use by another process; P0 measures latency and must run alone:"; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader; exit 3
  fi
}

# .p0-local.env (not in git): settings of this machine only, e.g. P0_NEIGHBOUR_SLOTS_URL=<address of the /slots of
# a model that shares the card and must go first> (docs/P0.md, "The neighbour goes first").
run() { source env.sh; if [ -f .p0-local.env ]; then set -a; source .p0-local.env; set +a; fi; gpu_free; $PYB -m bench.p0engine matrices/p0.json "$@"; }
# P0_DEADLINE=HH:MM (local): no cell starts that would end after it, e.g. before another job needs the card.
DL=(); [ -n "${P0_DEADLINE:-}" ] && DL=(--deadline "$P0_DEADLINE")

case "$STEP" in
  env)    P0_ENV_ONLY=1 setup ;;    # venvs and the base model only (before a catalog redesign)
  prepare) setup ;;                # everything that needs no GPU: venvs, model, catalogs, unit tests
  tables) tables ;;
  setup)  setup; tables ;;
  smoke)  run --smoke "${@:2}" ;;   # e.g. smoke --smoke-resume matrices/p0-smoke-<stamp>.events.jsonl: a failed cell once more
  all)    setup; tables; log "smoke: six short cells, both engines"; run --smoke; log "PASS. Next: bash scripts/p0/server.sh stage1" ;;
  stage1) run --stage 1 "${DL[@]}"; run --headline ;;
  stage2) run --stage 2 "${DL[@]}"; run --headline ;;
  status) source env.sh; $PYB -m bench.p0engine matrices/p0.json --headline ;;
  *) echo "usage: $0 [all|env|prepare|tables|setup|smoke|stage1|stage2|status]"; exit 2 ;;
esac
