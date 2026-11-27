# What "vLLM" means as a baseline in multi-LoRA papers

Task 5, part (a) and (b). This document has three jobs:

1. Define each baseline configuration precisely, the way the harness runs it (`bench/engines/`).
2. Record how the papers built each one, with sources.
3. Say which vLLM releases run on which GPU, so a re-baseline knows where it has to run.

The counts below (27 papers, five configurations, 11 of 40 papers stating a version) come from the companion literature study, not from this repo. The per-paper implementation details were checked by us in the papers' PDFs and artifact repos on 2026-11-25.

Every claim is marked **[V]** or **[I]**:
- **[V]** we read it in the primary source: the paper PDF, or the repo at the commit noted.
- **[I]** our inference.

## B1 to B5 at a glance

| id | name in the harness | what runs on the GPU | adapters per batch | adapter-switch cost | literature share (companion study) |
|---|---|---|---|---|---|
| B1 | `native` | 1 vLLM process, base weights, `--enable-lora` (punica/SGMV Triton kernels), `max_loras` GPU slots, `max_cpu_loras` host LRU | many | adapter copy host→GPU into a free slot (MB), no drain | 17 of 27 |
| B2 | `merged` | k vLLM processes, each serving merged weights W' = W + (α/r)·BA of one adapter; GPU memory split k ways | 1 per process | none while #adapters ≤ k; otherwise a whole-model swap inside a process | 6 of 27 |
| B3 | `base` | 1 vLLM process, base weights, no LoRA at all; every request runs the base model whatever adapter it names | — (no adapter) | none | 3 of 27 |
| B4 | `swap` | 1 vLLM process, one merged model resident; on adapter change: drain, reload weights, continue | 1 | full model weights (GB) + drain | 1 of 27 ("custom model swap") |
| B5 | — (not run) | vLLM for inference + a separate fine-tuning framework | — | — | 3 of 27 |

B5 is not a serving configuration of vLLM: it is a training+inference co-location setup. It is out of scope for the pilot, and we only document it here (below).

## B1, native multi-adapter path

**Definition (harness).** `bench/engines/vllm.py`, baseline `native`. One process with:
- `--enable-lora --max-loras S --max-cpu-loras C --max-lora-rank R`
- `--no-enable-prefix-caching`
- Adapters registered at runtime through `POST /v1/load_lora_adapter` (`VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`).
- A request names its adapter in the `model` field.

Adapters beyond S are evicted LRU to the host cache. Adapters beyond C are reloaded from disk.

**History.**
- **Introduction [V]:** PR #1804 "Add multi-LoRA support" was merged on 2024-01-23 and first released in v0.3.0 (2024-01-31, "Experimental multi-lora support").
- **Kernels:** the CUDA punica kernels needed `VLLM_INSTALL_PUNICA_KERNELS=1` at build time [I]. PR #5036 replaced them with Triton kernels, merged 2024-08-01, about v0.5.4 [V date, I release].
- **Knobs that changed meaning across releases:**
  - `--fully-sharded-loras`: PR #3524, merged 2024-04-27, first in v0.4.2 [V date, I release].
  - `--lora-extra-vocab-size`: deprecated by PR #23635 (2025-08-28) and removed by PR #28545 (2025-11-21), so it is gone from 0.12.0 [V date, I release].
  - The default `--max-loras` is 1 and the default `--max-cpu-loras` equals max_loras [I]. With these defaults a paper's "vLLM with LoRA" baseline serves one adapter per batch, unless the paper raised them.

**How the papers used it.** The companion study counts 17 papers. We did not re-read them one by one for this document. Versions are rarely stated (11 of 40 papers state one).

## B2, merged weights, k copies packed on one GPU

**Definition (harness).** `bench/engines/pool.py`, baseline `merged`, behind `bench/engines/swap_proxy.py`.

- **Checkpoints.** One merged checkpoint per adapter, built by `scripts/make_merged.py`. The merge is W + (lora_alpha/r)·B@A, computed in fp32 and stored in the base dtype (bf16). Each checkpoint is a complete HF directory: merged linear layers, plus a symlink to one shared file for the embeddings, norms and lm_head.
- **Check (2026-11-25).** `scripts/check_merged.py` compared a0000, a0064 and a0127 against HF PEFT's own `merge_and_unload` (fp32, cast to bf16): all 311 tensors are bit-identical. The merge also really changes the model: 97.9 % of the linear-layer elements differ from the base, and the per-tensor relative delta norm is at most 0.124. The 128 checkpoints take 340 GB and took about 1 h on CPU with 4 workers.
- **Processes.** k vLLM processes are launched one after another. Each gets `gpu_memory_utilization = budget/k` and has no LoRA flags.
- **Choosing k.** k is the number of copies that fit the budget, capped at the catalog size. Each copy must hold the weights, about 1.3 GiB of runtime overhead, and at least 4 × max_model_len tokens of KV cache. On stage 0 (12 GiB budget, Qwen3-1.7B, 3.8 GiB weights) this gives k = 2.
- **Routing.** A proxy on the usual port routes each request to the copy that owns its adapter. Adapter i goes to copy i mod k: a static partition, as in dLoRA (C29).
- **More adapters than copies.** If #adapters ≤ k, no copy ever swaps; this is S-LoRA's "vLLM-packed". If #adapters > k, each copy swaps among the adapters it owns, exactly as B4 does. This is dLoRA's "vLLM (uniform allocation)" and the only way the configuration can serve a 20- or 128-adapter catalog at all. S-LoRA reported "OOM" for that case instead.
- **Memory.** The total memory equals that of every other configuration (C30).

**S-LoRA "vLLM m-packed" (arXiv 2311.03285, §7.1, Table 3).**

The paper says [V]:
> "Because vLLM does not support LoRA, we merge the LoRA weights into the base model and serve the multiple versions of the merged weights separately. To serve m LoRA adapters, we run m vLLM workers on a single GPU, where multiple workers are separate processes managed by NVIDIA MPS. We statistically allocate the GPU memory proportionally to the average request rate for each process."

The code does [V] (github.com/S-LoRA/S-LoRA at c1ddf48):
- **Launch.** `benchmarks/launch_server.py` lines 87–102 fork one `python -m vllm.entrypoints.api_server --model {base_model} --swap-space 0 --gpu-memory-utilization {vllm_mem_ratio/num_adapter}` per adapter. Ports are 8000+i, and `vllm_mem_ratio` is 0.95, or 0.92 in the paper scripts.
- **No merging.** Every process loads the unmerged base model. No merged checkpoint is produced. This is cost-equivalent for timing but is not literally merged weights [I].
- **Memory split.** Memory is split equally, not proportionally to rate. With the α = 1 traces used, popularity is uniform, so the two coincide [I].
- **MPS.** It is started in `benchmarks/paper/synthetic/vllm/exp_cmds_a100-80_S2.sh`.
- **Routing.** It is static: adapter i goes to port 8000+i (`benchmarks/run_exp.py` lines 54–55, 262–264).
- **Streaming.** There is none, so the reported first-token latency equals the full latency.

The results [V], on one A100-80GB at request rate 10:
- vLLM-packed at n = 5 does 2.04 req/s against 8.05 for S-LoRA (S1), and 2.04 against 7.48 (S2).
- It reports OOM at n ≥ 100 (no n = 100 run exists in the repo).
- The S4 cell (3.83 req/s) comes from the repo's S3 setting.

Memory arithmetic at n = 5 [I]: each process gets about 14.7 GB, and the Llama-7B fp16 weights take about 13.5 GB. That leaves roughly 1 GB of KV cache per process, which is the main reason for the low throughput.

The vLLM version is not stated and not pinned. It is probably 0.2.x (late 2023) [I].

**dLoRA "vLLM (uniform allocation)" (OSDI '24, §7.1–7.2).** This one is B2 combined with B4.

The paper says [V]:
> "we deploy multiple vLLM instances on the same cluster and uniformly allocate resources between them … treats each LoRA LLM as an individual LLM has to swap the model parameters between host and GPU memory"

The code does [V] (github.com/LLMServe/dLoRA-artifact):
- **Not stock vLLM.** It is a mode of dLoRA's own fork of vLLM 0.1.4 (`ExecType.REPLICATED`).
- **Placement.** Adapters are placed statically: model i goes to engine i // per_group (`engine_manager.py`).
- **Swapping.** In `worker.py` the swap is a whole-model LRU `.to("cpu")` / `.to("cuda")`.
- **Weights.** Runs use `--use-dummy-weights`.

**ServerlessLoRA (arXiv 2505.14468) [V].** It reports "two configurations of vLLM v0.29.0: vLLM merged deploys a separate merged model for each adapter …". vLLM 0.29.0 is a real release (PyPI, 2026-09-09). The merge method is not described.

**Caveat specific to this box.** WSL2 has no NVIDIA MPS, so the k copies time-slice the GPU instead of running kernels concurrently. S-LoRA used MPS. The pilot measures B2 without MPS. Stage 1 on an L40S should run B2 both with and without MPS, as one more axis of "what the baseline means".

## B3, bare base model

**Definition (harness).** Baseline `base` in `bench/engines/vllm.py`: the B1 command without any LoRA flag. The `model` field of every request is the base model. Adapters are not registered, and the adapter-applied assertion is replaced by a check that every adapter maps to the base model. The workload is otherwise identical, so the number is a no-adapter upper bound, not a multi-LoRA result.

**Punica (arXiv 2310.18547, §7) [V].** This is B3 with B4's restriction and a zero switch cost.
> "We run backbone-only for FasterTransformer and vLLM since these two systems do not support LoRA models. We omit the model switching costs for baseline systems."

The vLLM commit is 928de46 (2023-10-16, about v0.2.1). Batching is FCFS: "baseline systems can only batch requests for the same LoRA models", with max batch 32.

The code is `benchmarks/bench_textgen_lora.py::lora_vllm_backbone` [V]: offline `LLMEngine` with dummy weights, and admission limited to requests of the current batch's adapter. The paper notes:
> "vLLM's throughput is slightly higher than Punica … because we run vLLM backbone-only"

The companion study counts 3 papers in B3. Only Punica is confirmed by our reading. The other two still need checking by the companion study's authors. Three attributions we checked are not vLLM baselines:
- CaraServe: all its baselines are LightLLM-based.
- Toppings: dLoRA is emulated inside LightLLM.
- Chameleon: S-LoRA only.

## B4, model swap on adapter change

**Definition (harness).** `bench/engines/pool.py`, baseline `swap` (k = 1), behind the same proxy.

- **Resident model.** One vLLM process holds one merged model at a time. It starts from `__base__`, the unmodified base split like the merged checkpoints.
- **Scheduling.** FCFS with pull-forward:
  - While the head of the queue is for the resident adapter, every queued request for that adapter is dispatched, including requests behind others.
  - When the head is for another adapter, nothing more is dispatched, the in-flight requests drain, and the process swaps.
  - A request never jumps one that is already at the head, so there is no starvation (C29).
- **The swap.** It is vLLM 0.34's in-place `reload_weights(weights_path=…)`, called through `POST /collective_rpc` with `VLLM_SERVER_DEV_MODE=1`. It reloads every parameter from the merged checkpoint on local disk or the page cache into the existing tensors, so CUDA graphs stay valid.
- **Measurement.** The proxy records every swap's duration, and each probe reports swaps/s and the total swap time.
- **What it models.** The swap cost is real: disk or page cache, deserialization, host→GPU copy, plus the drain. With 128 merged checkpoints (361 GB) on a 27 GB-RAM box, most swaps read from NVMe. dLoRA swapped from host memory. Both are "model swap"; the source of the weights is part of the configuration and is reported.

**Literature.**
- dLoRA's replicated mode, above [V].
- Punica emulates swapping but charges zero for it [V].
- S-LoRA §7.5 merges and switches inside S-LoRA itself, not vLLM [V].
- No paper we read used vLLM sleep/wake or process restarts.

## B5, vLLM paired with a separate fine-tuning framework (documented, not run)

- **FlexLLM (arXiv 2402.18789, §8.1) [V].** It uses "vLLM and LlamaFactory as the inference and finetuning systems". It runs on disjoint whole GPUs (4/8/16 A100), split 25/50/75 % between the two, with the vLLM V1 engine. The paper does not say whether vLLM served a LoRA adapter or the base model.
- **Loquetier (arXiv 2511.00101) [V].** It pairs S-LoRA with PEFT, not vLLM. The companion study should recheck this attribution.

## Releases: what runs where

We inspected the GPU code in each pinned venv with `cuobjdump --list-elf/--list-ptx`. No GPU was used for this; the inspection is static. A release runs on a GPU only if torch and the vLLM kernels contain SASS for that architecture or PTX that the driver can JIT-compile to it. The RTX 5080 is **sm_120** (consumer Blackwell) and needs CUDA ≥ 12.8. "arch-specific" PTX such as sm_90a does not JIT to a later GPU.

| release | torch (CUDA) | torch GPU code | vLLM kernels | runs on RTX 5080 (sm_120)? | Qwen3 | needs |
|---|---|---|---|---|---|---|
| 0.4.0.post1 (2024-04) | 2.1.2 (12.1) | SASS sm_50–86, no PTX | SASS sm_70–89, PTX sm_90; punica SASS sm_80–89 | **no**: torch has no sm_120 code | no (Qwen2 yes) | A100 / L40S |
| 0.6.3.post1 (2024-10) | 2.4.0 (12.1) | no sm_120, no PTX | SASS sm_70–89, no PTX; FA2 sm_80 | **no** | no (Qwen2 yes) | A100 / L40S |
| 0.8.5.post1 (2025-04) | 2.6.0 (12.4) | SASS up to sm_90a, no PTX | SASS up to sm_90a, PTX sm_52 | **no**: torch 2.6 has no CUDA 12.8 build | yes | A100 / L40S |
| **0.9.0.1** (2025-05) | 2.7.0 **+cu128** (12.8) | SASS sm_120 + PTX sm_120 | SASS sm_100, PTX sm_89/90 → JIT; **FA2 has no sm_120 code** | **no (runtime, 2026-11-26)**: default FA2 path: Triton 3.3.0 fails to compile vLLM's LoRA shrink kernel for sm_120 (`TritonGPUAccelerateMatmul` pass); TRITON_ATTN path: torch.compile "failed to get the hash of the compiled graph" | yes | A100 / L40S |
| **0.29.0** (2026-09) | 2.13.0 (13.2) | SASS sm_120 | SASS sm_120 | **no on WSL2 as installed (runtime, 2026-11-26)**: V2 runner needs pinned memory (off on WSL2 unless `VLLM_WSL2_ENABLE_PIN_MEMORY=1`); then FlashInfer's sampler JIT needs nvcc; with nvcc 13.2.78 the build still fails (`ptxas: Unsupported .version 9.5; current version is '9.2'`: some CUDA 13.5 component is still on the path). Toolchain fixed 2026-11-26 (C42: nvvm/crt/nvdisasm pinned to 13.2.78). **Runs since 2026-11-27** (`VLLM_WSL2_ENABLE_PIN_MEMORY=1`, in-repo CUDA_HOME): smoke cell valid; native goodput within 2–5 % of 0.34.0 at n = 1 and n = 20 (PILOT2.md, group E) | yes | — |
| **0.34.0** (2026-11, current) | 2.14.0 (13.2) | SASS sm_120 | SASS sm_120 | **yes**: used since stage 0 | yes | — |

Notes:
- **0.9.0.1 install.** Installed from PyPI, the 0.9.0.1 venv gets torch 2.7.0+cu126, which has no sm_120 code. It has to be installed with `--torch-backend=cu128`, which `env/vllm-0.9.0.1.lock.txt` records. Its default attention backend is FlashAttention-2, whose kernels are SASS-only for sm_80/90/100. The versions-smoke matrix therefore has a second cell with `VLLM_ATTENTION_BACKEND=TRITON_ATTN_VLLM_V1`. If FA2 fails at runtime and Triton works, then 0.9.0.1 runs here only with a different attention kernel than it would use on an A100. That changes what is being measured and must be reported as such.
- **What the literature used.**
  - Punica: commit 928de46 (about 0.2.1).
  - S-LoRA: unpinned, about 0.2.x.
  - dLoRA: a fork of 0.1.4.
  - FlexLLM: "v1" engine.
  - ServerlessLoRA: 0.29.0.

  Everything before 0.3.0 has **no native LoRA path at all**, so those papers' vLLM baselines are B2/B3/B4 by necessity. Re-running any release before 0.9 requires an **A100 (sm_80) or L40S (sm_89)** in the cloud: 0.1.4–0.8.5, which covers every 2023–2024 paper. On this box 0.34.0 and, since 2026-11-27, 0.29.0 run (PILOT.md, PILOT2.md); 0.9.0.1 fails at startup for the reasons in the table.
- **Model choice for a cross-release comparison.** Qwen3 needs vLLM ≥ 0.8.5 (`qwen3.py` is absent in 0.6.3.post1 and present in 0.8.5.post1). A comparison that includes 2024 releases needs a model that all of them support with LoRA, for example a Qwen2.5 or Llama-3.x model. The rented-GPU plan should use Llama-3.1-8B-Instruct, which is already the second Stage 1 model.
- **Other flag differences.** Releases before 0.11 have no `--kv-cache-memory-bytes` and no `--max-cudagraph-capture-size`. `bench/engines/vllm.py` maps the equal_kv arm to `--num-gpu-blocks-override` (block size 16) and maps the graph capture size to `--cuda-graph-sizes`. The flag mapping is tested in `tests/test_baselines.py`.
- **Venvs.** Separate pinned venvs are `.venv-vllm-<version>` (git-ignored), with lockfiles `env/vllm-<version>.lock.txt`. The 0.4.0.post1, 0.6.3.post1 and 0.8.5.post1 venvs exist only for the static inspection above. No lockfile is kept for them, because they cannot run here.

## Sources

- **Papers:** arXiv 2311.03285 (S-LoRA), 2310.18547 (Punica), 2401.11240 (CaraServe), 2411.17741 (Chameleon), 2402.18789 (FlexLLM), 2505.14468 (ServerlessLoRA), 2511.00101 (Loquetier); usenix.org/system/files/osdi24-wu-bingyang.pdf (dLoRA); Toppings, ATC '25.
- **Repos:** github.com/S-LoRA/S-LoRA (c1ddf48), github.com/punica-ai/punica, github.com/LLMServe/dLoRA-artifact.
- **vLLM:** release v0.3.0; PRs #1804, #3524, #5036, #23635, #28545; PyPI release dates.
- **Not read:** the S-LoRA MLSys camera-ready, Loquetier Appendix E, and the ServerlessLoRA and FlexLLM code.
