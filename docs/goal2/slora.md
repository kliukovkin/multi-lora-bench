# S-LoRA artifact: what its vLLM baseline loads

Written 2026-11-28 ~00:50 PST. Smoke-level only: no benchmark runs, no throughput numbers taken.
Working dir: `third_party/goal2/slora/` (clone in `src/`, venv in `.venv/`, private HF cache in `hf_home/`, logs `*.log`).

## 1. Status

**reached run.** The artifact's vLLM-baseline launch script (`benchmarks/launch_server.py --backend vllm-packed`)
started for real. It forked the vLLM API server(s) and each one printed its engine config: `model='huggyllama/llama-7b'`, fp16, TP=1, `load_format=auto`.
Each then crashed while building the model, before any weights were read:

```
NVIDIA GeForce RTX 5080 with CUDA capability sm_120 is not compatible with the current PyTorch installation.
The current PyTorch install supports CUDA capabilities sm_50 sm_60 sm_70 sm_75 sm_80 sm_86 sm_90.
...
  File ".../vllm/model_executor/layers/rotary_embedding.py", line 79, in _compute_inv_freq
RuntimeError: CUDA error: no kernel image is available for execution on the device
```

Versions: vllm 0.2.7 (my choice, see section 3), torch 2.1.2+cu121, xformers 0.0.23.post1, transformers 4.36.2 (downgraded from 5.20.2, which uv resolved by default), Python 3.10.22, driver 621.24.
The vLLM baseline cannot serve on sm_120 with any vLLM of that era, because torch 2.1 has no sm_120 kernels.
Everything below about what it loads comes from reading the code plus the engine-config lines it printed.

## 2. Artifact commit and the files that define the baseline

- Repo https://github.com/S-LoRA/S-LoRA, HEAD `c1ddf488781ea7f551cd0bb07bfd097124c93411` (2024-01-04, "Update README.md").
  `launch_server.py` first appeared in `2a2786b` "Initial release", 2023-11-07.
- **vLLM-packed launcher**: `benchmarks/launch_server.py:87-104`. It forks `num_adapter` processes. Each one runs
  `python -m vllm.entrypoints.api_server --model {base_model} --swap-space 0 --gpu-memory-utilization {vllm_mem_ratio/num_adapter} --disable-log-requests --host 127.0.0.1 --port {8000+i}`.
  - The `--vllm-mem-ratio` default is 0.95 (`launch_server.py:26`).
  - The script also has a single-server `vllm` backend (`launch_server.py:81-85`, `--swap-space 16`), but no paper script uses it.
- **Base model table**: `benchmarks/exp_suite.py:4-10`.
  - S1 and S2: `huggyllama/llama-7b`
  - S3 and S4: `huggyllama/llama-13b`
  - Real: `huggyllama/llama-7b`
- **Adapter table**: `benchmarks/exp_suite.py:12-20`.
  - S1: `dummy-lora-7b-rank-8`
  - S2: `dummy-lora-7b-rank-{64,32,16,8}`
  - S3: `dummy-lora-13b-rank-16`
  - S4: `dummy-lora-13b-rank-{64,32,16}`
  - Real: `tloen/alpaca-lora-7b`, `MBZUAI/bactrian-x-llama-7b-lora`
- **Client side**: `benchmarks/run_exp.py`.
  - `:52-55`: each request goes to the per-adapter URL.
  - `:81-86`: the request body is `{'prompt', 'max_tokens': output_len, 'ignore_eos': True}`.
  - `:262-264`: adapter i maps to `http://127.0.0.1:{8000+i}`.
  - `:140-150`: adapter names get the suffix `-{i}`.
- **Paper command files** (vLLM):
  - `benchmarks/paper/synthetic/vllm/exp_cmds_a10g_s2.sh:3-7`
  - `exp_cmds_a100-80_S2.sh:3-16`
  - `exp_cmds_a100-80_S3.sh:3-8`
  - Each starts with `nvidia-cuda-mps-control -d` (MPS daemon).
- **Paper results** (vLLM):
  - `benchmarks/paper/synthetic/vllm/synthetic_num_adapters_a10g_S2_vllm.jsonl`: 1 adapter.
  - `..._a100-80_S2_vllm.jsonl`: 1, 2, 4, 5 adapters.
  - `..._a100-80_S3_vllm.jsonl`: 2 adapters.
- **Workload suites** (`benchmarks/exp_suite.py`):
  - `:63-71` `a10g-num-adapter`
  - `:180-188` `a100-80-S2-num-adapter-vllm`
  - `:189-197` `a100-80-S3-num-adapter-vllm`
  - Request generator: `benchmarks/trace.py:33-61`.
- **PEFT baseline**:
  - `benchmarks/run_exp_peft.py:44-180` (benchmark loop) and `:269-305` (model load).
  - Commands: `benchmarks/paper/peft/exp_cmds.sh` and `exp_cmds_tab3.sh`.
- **README description**: `README.md:115-119`. It says "we merge the LoRA weights into the base model and serve the multiple versions of the merged weights separately. To serve m LoRA adapters, we run m vLLM workers on a single GPU ... managed by NVIDIA MPS."

## 3. What the vLLM baseline loads

**Base model (read from code, confirmed by the run's engine-config line).**
- `huggyllama/llama-7b` for S2 (a10g and a100-80 runs). `huggyllama/llama-13b` for S3 (a100-80).
- The weights are public, not gated. I fetched only config and tokenizer files (2.4 MB). The repo also has `model-0000{1,2}-of-00002.safetensors` and `.bin` shards.
- vLLM 0.2.7 with `load_format=auto` tries `*.safetensors` first, then `*.bin` (`vllm/model_executor/weight_utils.py:136-137`). Read from the installed vLLM, not the artifact.
- dtype auto, which becomes `torch.float16`. max_seq_len 2048.

**Adapters (read from code). The vLLM baseline loads no adapter weights at all.**
- Each forked vLLM server gets the same unmodified `--model huggyllama/llama-7b` (or 13b).
- No merged checkpoint is produced or referenced anywhere in the repo. I grepped for `merge`/`merge_and_unload`: the only merge code is S-LoRA's own merge/unmerge in `slora/server/router/*`.
- The adapter names (`dummy-lora-7b-rank-64-0`, ...) exist only on the client, as routing keys to ports.
- So "packed" in the artifact means: m identical copies of the base model, one per adapter, each in its own vLLM process. The README's "merged weights" are not materialized.
- *Inferred*: a merged LoRA has the same shape and FLOPs as the base model, so base copies are a cost-equivalent stand-in. But the copies serve base-model outputs, not adapter outputs.
- The adapters in the other systems are synthetic too:
  - S-LoRA's `dummy-lora-*` adapters are random. Their config comes from the name (`slora/mprophet/lora_config.py:38-55`): rank parsed from the name, target modules `q_proj, k_proj, v_proj, o_proj`.
  - The S-LoRA launcher passes `--dummy` only if the flag is given (`launch_server.py:55-56`).

**Number of model copies.** m = `--num-adapter`, one vLLM process per adapter, all on one GPU, under MPS.
- Each copy gets `gpu_memory_utilization = vllm_mem_ratio / m`.

| Run (paper command file) | Copies | Memory ratio | Utilization per copy |
|---|---|---|---|
| a10g S2 | 1 | 0.95 | 0.95 |
| a100-80 S2 | 1, 2 | 0.95 (default) | 0.95, 0.475 |
| a100-80 S2 | 4, 5 | 0.92 | 0.23, 0.184 |
| a100-80 S3 (13B) | 3 | 0.92 | 0.3067 |

- I verified the child commands exactly with a `python` shim on PATH that only echoes them (no GPU). Example, a100-80 S2 with 5 adapters: five commands, `--gpu-memory-utilization 0.184`, ports 8000-8004.
- The paper results only go up to 5 adapters (7B) and 2 adapters (13B). The jsonl files show throughput dropping at 5 copies (2.04 req/s vs 10.08 at 2).

**vLLM version.** Not pinned anywhere in the artifact: no requirements file, and `setup.py` lists no vllm.
- The README pins only S-LoRA's own stack: `1.13 <= PyTorch <= 2.0.1`, `triton==2.1.0`, CUDA 11.8 (`README.md:43-60`).
- *Inferred*: a vLLM without LoRA support from Nov 2023 or earlier (the README says "vLLM does not support LoRA"; multi-LoRA arrived in vLLM 0.3.0 in Jan 2024). That means 0.2.1 to 0.2.7.
- The flags and the `vllm.entrypoints.api_server` `/generate` body they use fit 0.2.x. I picked 0.2.7, the last such release.

**Launch flags.** Set by the script:
- `--swap-space 0`
- `--gpu-memory-utilization` as in the table above
- `--disable-log-requests`
- host 127.0.0.1, port 8000+i

Everything else is the vLLM 0.2.7 default (`vllm/engine/arg_utils.py:18-30`):
- `max_num_seqs=256`
- `max_num_batched_tokens=None` (becomes max_model_len, 2048)
- `block_size=16`
- `tensor_parallel_size=1`
- `enforce_eager=False`
- seed 0

There is no TP for the baseline.

**Workload fed to it** (read from code). Synthetic requests from `trace.py:33-61`:
- Adapter id drawn as `np.random.power(alpha)*num_adapters`.
- Gamma inter-arrival times with shape 1/cv², scale cv²/req_rate.
- Input and output lengths uniform on [8, 512).
- Dummy prompts, `ignore_eos=True`, `max_tokens=output_len`. No temperature field is sent, so vLLM 0.2.7 samples at its default T=1.0 (read: `run_exp.py:81-86`; default from `vllm/sampling_params.py`), unlike S-LoRA requests (`do_sample: False`).
- seed 42.

| Suite | num_adapters | alpha | req_rate | cv | duration |
|---|---|---|---|---|---|
| `a10g-num-adapter` | [1, 20, 50, 100, 200] | 1 | 2 | 1 | 300 s |
| `a100-80-S2-num-adapter-vllm` | 5 | 1 | 10 | 1 | 120 s |
| `a100-80-S3-num-adapter-vllm` | 2 | 1 | 10 | 1 | 120 s |

- The a10g vLLM jsonl has only the 1-adapter row.

**HF PEFT baseline** (read from code, not run).
- `AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=bfloat16, device_map="sequential", max_memory=15% of each GPU's memory)` (`run_exp_peft.py:297-305`). With `max_memory` that low, the rest presumably offloads to CPU (inferred).
- For each adapter group: `get_peft_model(loaded_base_model, LoraConfig(task_type="CAUSAL_LM", inference_mode=True, r=rank))`, with the rank parsed from the name, `split("-")[4]` (`:81-86`).
  - So the weights are freshly initialized, not loaded from disk.
  - target_modules is left at the PEFT default for llama, which is `q_proj, v_proj` (inferred from PEFT's default mapping).
  - PEFT's default init sets B=0, so outputs equal the base model (inferred).
- Requests are grouped by adapter. Max batch size is 6 (`:94`). Comments give 50 for the tab3 7B runs and 35 for 13B.
- Prompts are padded to the batch maximum and decoded token by token with an HF KV cache.
- The PEFT version is not pinned.

## 4. Ambiguous or missing

1. **No merged ("packed") weights.** The README says LoRA weights are merged into base copies. The launch code serves the plain base checkpoint m times. No merge script and no merged checkpoints are in the repo.
2. **The vLLM version or commit is not recorded anywhere** (no requirements, no lockfile, no log). The vLLM result jsonl files do not record it either; `gpu_peak_mem` is 0 in every row.
3. **The MPS setup is only `nvidia-cuda-mps-control -d`** in the command files. No MPS thread or memory limits are given. I did not start MPS: it is a system daemon outside my directory.
4. **Script and results drift.**
   - In `a100-80_S2_vllm.jsonl`, the 1, 2 and 4 rows have `duration: 300`, but the only matching suite (`a100-80-S2-num-adapter-vllm`) is 5 adapters at 120 s.
   - The commented-out commands in `exp_cmds_a100-80_S2.sh:7,10,13` reference a suite `a100-80-num-adapter-vllm` that does not exist in `exp_suite.py`.
   - So the 1, 2 and 4 rows can't be regenerated from the repo as it stands.
5. `launch_server.py` has no `a100-80` device branch (`:32-42`). It works for vllm-packed only because `--num-adapter` is always passed explicitly.
6. **Inferred quirk in PEFT**: `get_peft_model` is called repeatedly on the same `loaded_base_model` object (`run_exp_peft.py:86`). That probably stacks or re-injects LoRA layers across groups. Not verified.
7. The real-trace path (`exp_suite.py:19`, `run_exp.py:245-246`) needs `real_trace/clean_chat_conv_20231019.json`, which is not in the repo. No vLLM real-trace results exist.
8. The paper's sampling setting for vLLM is not stated in the code: no temperature is sent (see section 3).

## 5. Commands and outcomes

```
git clone https://github.com/S-LoRA/S-LoRA src          -> c1ddf48
uv venv .venv --python 3.10                              -> CPython 3.10.22
uv pip install vllm==0.2.7                               -> OK in 32 s (torch 2.1.2, xformers 0.0.23.post1, transformers 5.20.2)
uv pip install transformers==4.36.2 "numpy<2"            -> transformers 4.36.2, tokenizers 0.15.2
python -c "import vllm,torch; ..."                       -> 0.2.7 2.1.2+cu121 12.1 ['sm_50',...,'sm_90']
HF_HOME=hf_home snapshot_download(huggyllama/llama-7b, config/tokenizer only)  -> OK, 2.4 MB, public (not gated)
flock gpu.lock timeout 290 smoke.sh: launch_server.py --device a10g --model-setting S2 --backend vllm-packed --num-adapter 1
   -> engine config printed (model='huggyllama/llama-7b', dtype=torch.float16, max_seq_len=2048, load_format=auto, tensor_parallel_size=1)
   -> RuntimeError: CUDA error: no kernel image is available for execution on the device   (log: smoke_vllm_packed_n1.log)
same with --num-adapter 2  -> 2 engines started, both died with the same error             (log: smoke_vllm_packed_n2.log)
launch_server.py with an echo-only `python` shim (no GPU) -> exact child commands, quoted in section 3
nvidia-smi --query-compute-apps after each GPU step -> empty; no leftover processes from me
```

- I did not try building S-LoRA's own CUDA extension (`setup.py`, torch<=2.0.1, CUDA 11.8). It was out of scope for the baseline question and would hit the same sm_120 problem.
- Side effect: importing transformers 4.36.2 once with the repo's default `HF_HOME` created the marker file `.cache/huggingface/hub/version.txt` ("Migrating your old cache ... 0it"). Nothing was moved. I left it in place; all later steps used the private `third_party/goal2/slora/hf_home`.
- The helper script that launches under flock and kills the process group is `smoke.sh` in this session's scratchpad. It is not kept in the repo.
