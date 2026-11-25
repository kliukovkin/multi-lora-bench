#!/usr/bin/env bash
# Recreate both engine venvs exactly as used in SMOKE.md. Everything (Python
# interpreter, uv cache, wheels) stays inside the repo; no sudo needed.
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh

# uv-managed CPython ships Python.h; Ubuntu's system python3.12 does not
# (python3.12-dev missing), and Triton's JIT needs it.
uv python install 3.12
PY="$(uv python find --managed-python 3.12)"

# --torch-backend=auto picks the cu13x PyTorch index (has sm_120 / Blackwell kernels).
# cuda-toolkit[nvcc] pins nvcc/crt/nvvm to the runtime torch was built against;
# without it humming-kernels' unpinned nvidia-cuda-nvcc pulls a newer nvcc whose
# headers mismatch the runtime and every nvcc JIT build fails in CCCL.
uv venv --python "$PY" .venv-vllm
uv pip install --python .venv-vllm/bin/python --torch-backend=auto \
    "vllm==0.34.0" "peft==0.22.0" "cuda-toolkit[nvcc]==13.2.1"

uv venv --python "$PY" .venv-sglang
uv pip install --python .venv-sglang/bin/python --torch-backend=auto \
    "sglang[all]==0.5.23" "cuda-toolkit[nvcc]==13.2.2"

# Exact lockfiles:  uv pip install --python .venv-X/bin/python -r env/X.lock.txt --torch-backend=auto  (X = vllm, sglang, bench)

# Client side: load generator, tests, HF/PEFT reference, NVML guard. Never imports an engine.
uv venv --python "$PY" .venv-bench
uv pip install --python .venv-bench/bin/python --torch-backend=auto \
    "torch==2.14.0" "transformers==5.22.2" "peft==0.22.0" "safetensors==0.8.0" aiohttp numpy pytest accelerate nvidia-ml-py
