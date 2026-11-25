#!/usr/bin/env bash
# Stage-1 rehearsal: take a fresh Ubuntu 24.04 VM with an NVIDIA driver (e.g. 1x L40S 48 GB) to a passing
# smoke test with one command. Run from the repo root on the VM:
#     HF_TOKEN=hf_... bash scripts/stage1/provision.sh
# Steps: apt prerequisites (sudo), uv, in-repo Python + three venvs, preflight, model + adapter downloads /
# generation, unit tests, one short smoke matrix per engine. Stops at the first failure.
set -euo pipefail
cd "$(dirname "$0")/../.."
log() { echo "[provision $(date +%T)] $*"; }

log "1/8 driver"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || { echo "no NVIDIA driver"; exit 1; }

log "2/8 apt prerequisites (needs sudo: git, gcc for Triton/FlashInfer JIT, curl)"
need=(); for p in git build-essential curl ca-certificates; do dpkg -s "$p" >/dev/null 2>&1 || need+=("$p"); done
if [ ${#need[@]} -gt 0 ]; then sudo apt-get update -y && sudo apt-get install -y "${need[@]}"; fi

log "3/8 uv"
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }

log "4/8 venvs (in-repo CPython 3.12; vLLM 0.34.0, SGLang 0.5.23, client)"
source env.sh
export HF_HUB_OFFLINE=0          # downloads allowed during provisioning
bash scripts/setup_envs.sh

log "5/8 preflight (fails fast)"
.venv-bench/bin/python scripts/stage1/preflight.py --models Qwen/Qwen3-8B meta-llama/Llama-3.1-8B-Instruct --allow-missing-gated

log "6/8 models + adapter catalogs"
.venv-bench/bin/hf download Qwen/Qwen3-8B --exclude "*.pth" >/dev/null
if .venv-bench/bin/python scripts/stage1/preflight.py --check-access meta-llama/Llama-3.1-8B-Instruct; then
  .venv-bench/bin/hf download meta-llama/Llama-3.1-8B-Instruct --exclude "original/*" >/dev/null
else
  log "Llama-3.1-8B-Instruct not accessible with this HF token (gated: the account must accept the license) - skipping"
fi
bash scripts/stage1/make_catalogs.sh Qwen/Qwen3-8B
export HF_HUB_OFFLINE=1

log "7/8 unit tests"
.venv-bench/bin/python -m pytest -q

log "8/8 smoke matrix (one short cell per engine, guarded, adapter-applied assertion)"
.venv-bench/bin/python -m bench.matrix matrices/stage1-smoke.yaml
log "PASS"
