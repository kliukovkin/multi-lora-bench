# Punica artifact: what its "vLLM baseline" loads

Checked 2026-11-28, 00:39 to 00:55 PST. Work dir: `third_party/goal2/punica/` (clone in `src/`, venv in `.venv/`).

## 1. Status: reached run (launch script started, then failed on the GPU)

- The artifact's own vLLM baseline entry point ran unmodified: `python -m benchmarks.bench_textgen_lora --system vllm_backbone --model 7b --batch-size 1 --num-batches 1`.
- vLLM was not built from source. The PyPI wheel `vllm==0.2.1.post1` installed and brought in `torch==2.0.1+cu117`, `xformers==0.0.22` and `triton==2.0.0`.
- **First blocker: the model id is gone from the Hub.** `decapoda-research/llama-13b-hf` no longer exists there (an anonymous request gets HTTP 401 "Invalid username or password.", which is how the Hub answers for a missing repo). Verbatim error:
  `OSError: decapoda-research/llama-13b-hf is not a local folder and is not a valid model identifier listed on 'https://huggingface.co/models'`
- **Workaround, which counts as a deviation:** I put a stand-in `config.json` at `src/decapoda-research/llama-13b-hf/config.json`. Its content is my reconstruction of the original decapoda LLaMA-13B config (`model_type: llama`, `architectures: ["LLaMAForCausalLM"]`, vocab 32000). Because the path is relative, transformers resolves the local folder first, so the script itself stays unmodified. All shape fields are overridden by the script's `FakeModelConfig` anyway (see section 3).
- **Second blocker, the final one: no sm_120 kernels.** With the stand-in config in place, the script resolved its configs and downloaded the tokenizer (`hf-internal-testing/llama-tokenizer`). Then torch printed:
  `NVIDIA GeForce RTX 5080 with CUDA capability sm_120 is not compatible with the current PyTorch installation. The current PyTorch install supports CUDA capabilities sm_37 sm_50 sm_60 sm_70 sm_75 sm_80 sm_86.`
  After that the process made no progress and was killed by `timeout 300` (exit 124). No GPU process was left behind.
- A separate 1-line check with the same torch gives `RuntimeError: CUDA error: no kernel image is available for execution on the device`.
- **Conclusion:** the baseline cannot run on this GPU with any vLLM of that era. vLLM 0.2.x wheels pin torch 2.0/2.1 built for CUDA 11.x/12.1, none of which has sm_120.

## 2. Artifact and defining code

- Repo: https://github.com/punica-ai/punica, HEAD `591b59899f0a20760821785d06b331c8a2e5cb86` (2024-01-08, tag v1.1.0 line). Submodules: cutlass v3.2.1 (`5cd735c`), flashinfer `89a761f`, nvbench `39b2770`.
- LoRA vLLM baseline: `benchmarks/bench_textgen_lora.py:484` `lora_vllm_backbone()`
  - `:506` config hack: `_CONFIG_REGISTRY["llama"] = FakeModelConfig`
  - `:510-516` `EngineArgs(...)`
  - `:537-545` same-adapter batching rule
  - `:552-557` `SamplingParams`
  - `:612` registered as `"vllm_backbone"`
- CLI: `benchmarks/bench_textgen_lora.py:618-640`
- Sweep driver (the paper-figure matrix): `benchmarks/bench_textgen_lora_all.py:17-40`
- Workload generators:
  - `benchmarks/bench_textgen.py:29-43` `generate_request_set`
  - `benchmarks/benchmark_utils.py:100` `get_lora_lens`
- Model shapes: `benchmarks/bench_textgen.py:502-516` `MODEL_CFGS`
- Non-LoRA vLLM baseline (backbone-only text-generation benchmark): `benchmarks/bench_textgen.py:390` `textgen_vllm()`. It uses the identical EngineArgs at `:410-417`.
- History:
  - vLLM baseline added 2023-08-07 (`01f1af7`, `ed72b11`, which then used `use_dummy_weights=True`).
  - Switched to `load_format="dummy"` in `63478a5` (2023-09-16).
  - LoRA variant `lora_vllm_backbone` added in `b808b16` (2023-10-20).
  - `num_kv_attention_heads` line added in `51abc79` (2023-10-26).

## 3. What the vLLM baseline loads

**Base model:**
- (read from code) `EngineArgs(model="decapoda-research/llama-13b-hf", tokenizer="hf-internal-testing/llama-tokenizer", dtype="float16", load_format="dummy")`.
- That id is the same for both `--model 7b` and `--model 13b`. The real dimensions come from `FakeModelConfig`, which overrides layers, heads, hidden and intermediate sizes from `MODEL_CFGS`:
  - 7b: 32 layers, 32 heads, hidden 4096, intermediate 11008
  - 13b: 40 layers, 40 heads, hidden 5120, intermediate 13824
- The hub repo is only used for `config.json`, i.e. for `model_type`, vocab size and so on.

**Weights:**
- (read from code + vLLM 0.2.1 `model_loader.py:96-100`) `load_format="dummy"` means random-initialised weights (`initialize_dummy_weights`). No real checkpoint is downloaded.

**LoRA:**
- (read from code) The vLLM baseline serves no LoRA at all: base model only, a single copy.
- `lora_cfg` (rank, default 16) is passed in but never used in `lora_vllm_backbone`.
- Multi-tenancy is emulated by the scheduler loop (`:537-545`): a new request joins the running batch only if its `lora_idx` equals that of the requests already running. At most one request is added per `llm_engine.step()`.
- In effect this is "one model per adapter, run one adapter's requests at a time, with zero swap cost". It is not merged models, and there are not multiple copies.
- (inferred) `lora_idx` is shuffled (`:48-51`), so for `uniform`/`zipf` the effective batch is usually tiny.

**vLLM version:**
- Not pinned anywhere: no requirements file, and `pyproject.toml` lists only torch, transformers, numpy plus dev extras without vllm.
- (inferred from commit dates and API use) The API used (`load_format="dummy"`, `add_request(prompt_token_ids=...)`, `vllm.transformers_utils.config._CONFIG_REGISTRY`) fits vLLM 0.1.4 through 0.2.x. The LoRA bench date (2023-10-20) suggests 0.2.0 or 0.2.1; I used 0.2.1.post1.

**Engine flags:**
- (read) Only the four above are set. Everything else is a vLLM 0.2.1 default.
- (run, via my probe script that reproduces the hack and calls `create_engine_configs()`, no GPU) Resolved config for both 7b and 13b:
  - `max_model_len=2048` (LlamaConfig default `max_position_embeddings`)
  - `max_num_batched_tokens=2048`
  - `max_num_seqs=256`
  - `gpu_memory_utilization=0.9`
  - `swap_space=4 GiB`
  - `block_size=16`
  - `tensor_parallel_size=1`
  - `seed=0`
  - fp16
- Batch size is capped by the script (`--batch-size`, default 16; the sweep uses 32), not by vLLM.

**Sampling:**
- `n=1`, `temperature=0.0` (greedy), `ignore_eos=True`, `max_tokens=output_len`.
- Prompts are random token ids in [0, 32000).

**Workload (read; counts computed with the artifact's own functions):**
- Sweep: `batch_size=32`, `num_batches=32` (1024 requests), `maxlen=2048`, models 7b and 13b.
- Popularity settings:
  - `bmm` = 1 adapter ("Identical")
  - `uniform` = 32 adapters x 32 requests
  - `zipf:1.5` = 16 adapters (largest 291, 194, 157, ...)
  - `bgmv` = 1024 adapters ("Distinct")
- `bgmv` is skipped for every non-punica system (`bench_textgen_lora_all.py:26`).
- Prompt length is lognormal(0.8, -1, 18), clipped to [1, 2046]. Total length is uniform in [0, 2048) with total ≥ prompt+2. Seed `0xABCDABCD987`.
- Over 1024 requests: mean prompt 23.6 tokens (max 506), mean output 986 tokens (max 2033).
- Requests are issued closed-loop, first come first served, with no arrival process.
- Throughput is computed as `(prompt+new tokens)/duration`.
- Only numbers about the request set were computed. Nothing was measured.

## 4. Ambiguous or missing

- No vLLM version or commit pin, and no environment or lock file for any baseline (vLLM, DeepSpeed, HF, FasterTransformer).
- The base-model id `decapoda-research/llama-13b-hf` has been deleted from the Hub, so the script cannot start as shipped. The original `config.json` is not in the artifact; my stand-in is a reconstruction.
- `FakeModelConfig` sets `num_kv_attention_heads`, which is not a LlamaConfig field (the real one is `num_key_value_heads`). (inferred) This is harmless for 7b/13b, which are MHA, but GQA shapes such as `70b-1layer` would silently run as MHA under vLLM.
- `dtype` is hard-coded to `"float16"` in EngineArgs. `--dtype bfloat16` only changes the `torch_dtype` field in the HF config.
- The README figure (`assets/textgen.png`) shows a "Distinct" setting, but the sweep never runs `vllm_backbone` on `bgmv`/Distinct. The plotting script and raw result JSONLs (`data/`) are not in the repo, so the figure cannot be traced to specific runs.
- The paper's exact baseline environment (GPU, vLLM version) is not recorded in the artifact.

## 5. Commands and outcomes

1. `git clone --recursive https://github.com/punica-ai/punica.git src`: OK at `591b598`.
2. `uv venv .venv --python 3.10`, then `uv pip install vllm==0.2.1.post1`: OK (wheel). It pulled `transformers 5.20.2`, which I downgraded with `uv pip install transformers==4.34.1 "numpy<2" scipy pytz "pydantic<2" "fastapi<0.100"`. These pins are my choice, era-matched to Oct 2023.
3. First run of the script (offline env unset): `OSError: decapoda-research/llama-13b-hf is not a local folder and is not a valid model identifier ...`, exit 1. No GPU process.
4. Stand-in config plus config probe (`CUDA_VISIBLE_DEVICES=""`, scratch script `probe_cfg.py`): resolved configs as listed in section 3.
5. Second run of the script under `flock ... timeout 300`: tokenizer downloaded (about 2.3 MB). Then the sm_120 incompatibility warning (verbatim above), then a hang until timeout, exit 124. No GPU process left (`nvidia-smi --query-compute-apps` empty).
6. torch kernel check under `flock ... timeout 90`: `RuntimeError: CUDA error: no kernel image is available for execution on the device`.

No benchmark or throughput numbers were produced. No weights were downloaded, only config and tokenizer files.
