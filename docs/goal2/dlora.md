# dLoRA (OSDI'24) artifact: what its "vLLM" baseline loads

Date: 2026-11-28 00:40–00:55 PST. Box: RTX 5080 16 GB (sm_120), driver 621.24 / CUDA 13.5, WSL2.
Work dir: `third_party/goal2/dlora/` (clone `artifact/`, venv `.venv/`, CUDA 12.1 nvcc redist `cuda-12.1/`, `build.log`).

## 1. Status: **failed to build** (the baseline is fully determined by code-reading)

We installed the stack the artifact pins (python 3.9, torch 2.1.0+cu121, CUDA 12.1 nvcc) and ran `pip install -e .`. The build failed on the first CUDA kernel:

```
nvcc ... -gencode arch=compute_120,code=sm_120 ... csrc/cache_kernels.cu
nvcc fatal   : Unsupported gpu architecture 'compute_120'
RuntimeError: Error compiling objects for extension
```

Fixing that flag would not be enough. The pinned torch cannot run any kernel on this GPU:

```
NVIDIA GeForce RTX 5080 with CUDA capability sm_120 is not compatible with the current PyTorch installation.
The current PyTorch install supports CUDA capabilities sm_50 sm_60 sm_70 sm_75 sm_80 sm_86 sm_90.
RuntimeError: CUDA error: no kernel image is available for execution on the device
```

(The output came from `torch.ones(4,device='cuda')*2`. `torch.cuda.get_arch_list()` lists only `sm_*` targets and no `compute_*` PTX, so there is nothing to JIT.) The baseline server was never launched. Everything in §3 comes from the source.

## 2. Artifact inspected

- Repo: https://github.com/LLMServe/dLoRA-artifact, branch `main`, commit **`75f1c439446fe194b1df8a24982ef9067841fab5`** (2024-05-28, "nits"). The repo has 9 commits; the first is `72ba0ba` "init", dated 2024-04-25.
- The repo is a **fork of vLLM 0.1.4** (`vllm/__init__.py`: `__version__ = "0.1.4"`). No upstream vLLM commit is recorded.
- The "vLLM" baseline is **not a separate vLLM install**. It is a mode of the same forked engine: `--exec-type 1`.

Files and lines that define it:

| What | path:line |
|---|---|
| Execution modes `REPLICATED=1, PEFT=2, LORA=3` | `vllm/config.py:17-20` |
| README: "For each execution type(vLLM, Peft, dLoRA) … $exec_type is in {1, 2, 3}"; 7b/13b: tp=1, num_groups=32, num_models=128; 70b: tp=4, num_groups=8, num_models=32 | `ae_scripts/README.md:115-120` (Fig 9), `:185-189` (Fig 12) |
| Server launch command (the same for all three systems) | `ae_scripts/run_server.sh:68` |
| Model ids (comment) | `ae_scripts/run_server.sh:60-62` |
| Slurm wrapper, node count | `ae_scripts/start_server.sh:18-26`, `ae_scripts/alloc.sh:5` |
| Engine defaults (max_num_seqs, max_num_batched_tokens, gpu util, …) | `vllm/engine/arg_utils.py:10-35` |
| REPLICATED: models per engine = num_models // num_groups | `vllm/engine/async_llm_engine.py:545-548` |
| REPLICATED: static model→engine mapping, no LoRA placement | `vllm/engine/engine_manager.py:100-106`, `:213-220` |
| REPLICATED worker: one full model object per "adapter", N of them on GPU | `vllm/worker/worker.py:98-106` |
| GPU-resident copies hard-coded: 4 if "7b" in the model name, else 2 | `vllm/worker/worker.py:601-606` |
| LRU swap of whole model copies CPU↔GPU at execution time; each model's sub-batch runs separately | `vllm/worker/worker.py:504-525` |
| Dummy weights: uniform(-1e-3, 1e-3) on every param | `vllm/model_executor/model_loader.py:60-68`, `vllm/model_executor/weight_utils.py:220-231` |
| Hard-coded "lora_size = 100925440" for non-LORA modes (manager bookkeeping only) | `vllm/worker/worker.py:268` |
| Workload client | `benchmarks/benchmark_serving.py:37-100, 160-172, 233-241, 305-345`; `ae_scripts/fig9_*.sh`, `fig12.sh` |

## 3. What the "vLLM" baseline loads (read from code unless marked *inferred*)

### Base model
- `NousResearch/Llama-2-{7,13,70}b-hf` (`--model NousResearch/Llama-2-${model}b-hf`, `run_server.sh:68`). These are public, ungated mirrors.
- Tokenizer: `hf-internal-testing/llama-tokenizer`.
- With `--use-dummy-weights`, **no checkpoint weights are ever loaded**. Only `config.json` is read, then every parameter is filled with uniform(-1e-3, 1e-3).

### Adapters
- **None exist.** There are no LoRA files anywhere in the artifact.
- In the vLLM baseline, each "LoRA model" is **a separate full copy of the base model with its own random dummy weights**. This stands for an adapter merged into its own model copy: `self.models[i] = get_model(...)` for `i in range(num_models_per_engine)`, at `worker.py:102-104`.
- Rank is irrelevant here because nothing is low-rank.
- For comparison, the dLoRA mode (`exec_type 3`) uses `--max-r` default 16 with zero-initialized LoRA buffers (`arg_utils.py:34`, `lora_engine.py:26-33`). The PEFT mode uses r=16, alpha=1, all q/k/v/o/gate/up/down projections (`worker.py:113-114`).

### Serving mechanism
- This is **not** vLLM's own multi-LoRA support (vLLM 0.1.4 had none).
- Each engine (one per GPU group) holds `num_models // num_groups` full model copies:
  - `_get_num_model_in_gpu` keeps 4 copies on the GPU for 7B and 2 for 13B/70B. The rest stay in CPU RAM.
  - On a request for an off-GPU copy, the least-recently-used copy is moved `.to("cpu")` and the requested one `.to("cuda")`. This is a whole-model swap.
- Within one scheduler step, the batch is split by model id and each copy runs its own forward pass, one after another (`worker.py:507-525`). Requests for different "adapters" are never batched together.
- Request→engine routing is static: `model_id // num_model_per_group` (`engine_manager.py:102-105`). There is no migration or replication.
- Resulting copies per engine (*arithmetic, inferred*):

| Config | Copies per engine | Resident on GPU | Swapping? |
|---|---|---|---|
| Fig 9, 7B (128 models / 32 groups) | 4 | 4 | Never needed (*inferred*) |
| Fig 9, 13B (128 / 32) | 4 | 2 | Yes |
| Fig 9, 70B tp=4 (32 / 8) | 4 | 2 | Yes |
| Fig 12, 7B, 8 groups, 16/32/64/128 models | 2 / 4 / 8 / 16 | 4 | Grows with model count |

### Version pinned
- The forked vLLM 0.1.4 in this repo.
- README pins python 3.9, torch 2.1.0, pytorch-cuda 12.1, conda cuda-toolkit 12.2.0.
- `requirements.txt` gives only lower bounds: `torch >= 2.0.0`, `transformers >= 4.31.0`, `xformers >= 0.0.21`, `ray >= 2.5.1`, `pydantic < 2`.

### Launch flags
`run_server.sh:68`, plus defaults from `arg_utils.py`:
- `--swap-space 16` (GiB CPU per GPU), `--disable-log-requests`, `--use-dummy-weights`, `--worker-use-ray --engine-use-ray`, `--exec-type 1`, `--migration-type 3` (unused in REPLICATED), `--policy credit` (the default).
- `--num-models 128 --num-groups 32 -tp 1` for 7B/13B; `--num-models 32 --num-groups 8 -tp 4` for 70B. So 32 GPUs on 4 nodes × 8 GPUs (`alloc.sh`: `--gres=gpu:8`).
- Unset flags fall back to the fork's defaults: `max_num_seqs=16`, `max_num_batched_tokens=4096`, `gpu_memory_utilization=0.90`, `block_size=16`, `dtype=auto` (*inferred*: fp16 from the NousResearch config), `max_model_len` = `max_position_embeddings` (4096 for Llama-2, *inferred*).
- **The same flags are used for all three systems.** Only `--exec-type` differs.
- GPU type is not stated in the artifact. *Inferred*: A100-80GB (the paper's testbed), consistent with 4 × 7B fp16 copies resident per GPU.

### Workload fed to it
- `benchmark_serving.py`, `--backend vllm`, ShareGPT V3 unfiltered. Filters: drop prompts or outputs under 4 tokens, drop prompts over 1024 tokens or prompt+output over 2048 (`--max_len` default).
- Output length = the real ShareGPT completion length, with `ignore_eos=True` and temperature 1.0.
- Arrivals: Azure Functions traces mapped to model ids (`vllm/workload_generator/trace.py:127+`), gamma distribution with cv=1, `--interval 60`, `--start_time 0.0.0 --end_time 0.2.0`.
- Fig 9 vLLM rates (req/s; num_prompts = 100 × rate in the lines checked):

| Script | Rates | num-models |
|---|---|---|
| maf1_7b | 2, 4, 6, 8, 10, 12 | 128 |
| maf2_7b | 1, 2, 4, 6, 8, 10 | 128 |
| maf1_13b | 0.25 – 4 | 128 |
| maf2_13b | 0.25 – 3 | 128 |
| maf1_70b / maf2_70b | 0.1 – 0.8 | 32 |

- Fig 12: azure_v2, rate 24, 3200 prompts, end 0.6.0.

## 4. Ambiguous or missing
- **No real adapters and no real base weights.** All three systems run on dummy random weights. The "vLLM" baseline is the authors' own multi-copy mode inside their fork, not stock vLLM. Calling it "vLLM" means "vLLM engine, one merged model per adapter, LRU model swapping", and the paper's exact meaning should be checked against this.
- **The copy count is a hard-coded heuristic** (`"7b" in name` → 4, else 2). It is not derived from memory and is tied to an unstated 80 GB GPU.
- **The exec-type → system mapping is inferred.** It comes from the README's ordering "(vLLM, Peft, dLoRA)" ↔ {1,2,3} together with the enum names. No line says "1 = vLLM" outright.
- **The submodule `PEFT-Dist` is not pinned.** It is declared in `.gitmodules`, but the tree has no gitlink, so no commit is recorded (its HEAD today is `e0fa5bcf0e167570d4a9b3be489d6423297decad`). `vllm/worker/worker.py:25` imports `from peft import create_lora_model, …`, which stock PEFT does not have. So **even the vLLM baseline cannot be imported without PEFT-Dist**.
- No upstream vLLM commit, no lock file, no exact versions of transformers, xformers or ray.
- The launch requires Slurm (`salloc`/`srun -p llm_s`) and Ray across 4 nodes. `run_server.sh` detects the master by matching `ip a` against `$master_ip/24`. There is no single-GPU recipe for the end-to-end baseline (Fig 10 uses 1 group but with exec_type 3).
- The dataset and traces must be downloaded separately (ShareGPT and the Azure 2019/2021 traces). They are not included.

## 5. Commands run
1. `git clone https://github.com/LLMServe/dLoRA-artifact artifact`: OK, at `75f1c43`.
2. `uv venv .venv --python 3.9`, then `uv pip install torch==2.1.0 --index-url …/whl/cu121`: OK (2.1.0+cu121).
3. `flock gpu.lock timeout 120 python -I -c "torch.ones(4,device='cuda')*2"`: failed with `no kernel image is available for execution on the device` (sm_120 not in the arch list).
4. `uv pip install nvidia-cuda-nvcc-cu12==12.1.105 …`: the wheel ships only `ptxas`, no `nvcc`. `ptxas -arch=sm_120` gives `ptxas fatal : Value 'sm_120' is not defined for option 'gpu-name'`.
5. `uv pip install --no-build-isolation --no-deps -e ./artifact` with no CUDA_HOME: `RuntimeError: Cannot find CUDA_HOME. CUDA must be available to build the package.`
6. Downloaded the NVIDIA redist `cuda_nvcc` and `cuda_cudart` 12.1.105 archives (no login needed) into `cuda-12.1/`. `nvcc --list-gpu-arch` stops at `compute_90`.
7. `CUDA_HOME=cuda-12.1 flock gpu.lock timeout 280 uv pip install --no-build-isolation --no-deps -e ./artifact`: failed with `nvcc fatal : Unsupported gpu architecture 'compute_120'` (full log in `third_party/goal2/dlora/build.log`).
8. After each GPU-touching step, `nvidia-smi --query-compute-apps` showed no processes left over. No weights, datasets or traces were downloaded, and no benchmark was run.
