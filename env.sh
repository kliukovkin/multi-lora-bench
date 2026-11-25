# Source this before running anything: keeps every cache inside the repo.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export UV_CACHE_DIR="$REPO/.cache/uv"
export HF_HOME="$REPO/.cache/huggingface"
export XDG_CACHE_HOME="$REPO/.cache/xdg"
export TRITON_CACHE_DIR="$REPO/.cache/triton"
export VLLM_CACHE_ROOT="$REPO/.cache/vllm"
export FLASHINFER_WORKSPACE_BASE="$REPO/.cache/flashinfer"
export TORCHINDUCTOR_CACHE_DIR="$REPO/.cache/inductor"
export UV_PYTHON_INSTALL_DIR="$REPO/.cache/uv-python"
export SGLANG_CACHE_DIR="$REPO/.cache/sglang"
export SGLANG_JIT_CACHE_DIR="$REPO/.cache/sglang/jit"
# The model is cached; never hit the Hub during runs (unset to download a new model).
export HF_HUB_OFFLINE=1
# CUDA's PTX JIT cache (vLLM 0.9.0.1 JIT-compiles its sm_90 PTX on sm_120); default would be ~/.nv
export CUDA_CACHE_PATH="$REPO/.cache/nv"
export CUDA_CACHE_MAXSIZE=4294967296
