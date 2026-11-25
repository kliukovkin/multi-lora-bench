# Stage-0 smoke test (debug box)

**Purpose:** shake out bugs in the environment and harness. Nothing here is a
benchmark result: WSL2, a consumer GPU shared with the Windows desktop, one
request at a time.

**Result:** both engines serve Qwen/Qwen3-1.7B with 8 runtime-registered LoRA
adapters, every adapter changes the output, and both shut down cleanly. vLLM worked
after one environment fix. SGLang needed five, and it showed run-to-run
nondeterminism in its default mode (see [Problem 7](#7-sglang-greedy-decoding-is-not-run-to-run-deterministic-by-default)).

| | vLLM | SGLang |
|---|---|---|
| Smoke test | **pass** | **pass** (default mode, and with `--enable-deterministic-inference`) |
| All 8 adapters change the output | yes (7 change the text; all 8 change the logprobs) | yes (same 7 change the text; all 8 change the logprobs) |
| Base output repeatable (greedy, same seed) | bit-exact | **no**: up to ~0.09 nats of logprob drift, sometimes flips a token. Bit-exact with `--enable-deterministic-inference` |
| Adapter load, `POST /…/load_lora_adapter` (all runs) | 8.6–18.4 ms | 4.8–95 ms (first load in a fresh JIT cache: **2.9 s**) |
| Server start → ready (cold caches / warm caches) | 142 s / 33–39 s | 77 s / 24–25 s |
| GPU memory used by engine | ~11.4 GB (set by the 0.70 fraction I chose, not by what it needs) | ~11.7 GB default; ~13.4 GB deterministic |
| Clean shutdown on SIGINT | yes, exit 0 | yes, but **exit code 1** (KeyboardInterrupt traceback; all processes gone, memory freed) |

## Environment

- Windows host + WSL2 Ubuntu 24.04, kernel `6.18.58.1-microsoft-standard-WSL2`
- NVIDIA GeForce RTX 5080 16 GB (sm_120, Blackwell). Windows driver 621.24 (`nvidia-smi` reports 620.73.02, CUDA UMD 13.5). There is **no** system CUDA toolkit.
- Desktop/host processes use roughly 0.5–2.6 GB of GPU memory, and that changes during a run (see the memory caveat below).
- 27 GB RAM; `uv 0.13.10`; CPython **3.12.16** (uv-managed, installed inside the repo, see Problem 1)

### Exact versions

Full lockfiles are in [`env/vllm.lock.txt`](env/vllm.lock.txt) and
[`env/sglang.lock.txt`](env/sglang.lock.txt). To rebuild both venvs, run
[`scripts/setup_envs.sh`](scripts/setup_envs.sh).

| package | `.venv-vllm` | `.venv-sglang` |
|---|---|---|
| engine | **vllm 0.34.0** (latest on PyPI, 2026-11-24) | **sglang 0.5.23** (latest on PyPI, 2026-11-24) |
| torch | 2.14.0+cu132 | 2.14.1+cu132 |
| `torch.cuda.get_arch_list()` | includes `sm_120` | includes `sm_120` |
| transformers | 5.22.2 | 5.19.0 |
| peft | 0.22.0 | — (not needed) |
| triton | 3.8.0 | 3.8.0 |
| flashinfer-python | 0.7.3 | 0.7.2 |
| cuda-toolkit / nvcc / cudart | 13.2.1 / 13.2.78 / 13.2.75 | 13.2.2 / 13.2.86 / 13.2.86 |
| humming-kernels | 0.1.19 | 0.1.12 |
| safetensors | 0.8.0 | 0.8.0 |

Both venvs were installed with `uv pip install --torch-backend=auto`, which picked
the cu132 PyTorch index. Before launching anything I checked Blackwell support
directly: `torch.cuda.get_device_capability() == (12, 0)` and a bf16 matmul runs.

### Keeping everything inside the repo

`source env.sh` points every cache at `./.cache/` (gitignored): the uv cache,
uv-managed Python, the Hugging Face hub, and the Triton, vLLM, inductor,
FlashInfer and SGLang caches, including the SGLang JIT cache. No sudo or apt was
needed. Several caches had leaked into `~/.cache` before all of these variables
were set (Problem 6). I deleted those, and the final runs leave `~/.cache` untouched.

## How to run

```bash
source env.sh
# adapters (also done by the smoke test's prerequisites)
.venv-vllm/bin/python scripts/make_synthetic_adapters.py \
    --base-model Qwen/Qwen3-1.7B -n 8 -r 16 --targets qv --out-dir adapters
# smoke tests (launch server, load 8 adapters, compare, shut down)
HF_HUB_OFFLINE=1 .venv-vllm/bin/python   scripts/smoke_test.py --engine vllm
HF_HUB_OFFLINE=1 .venv-sglang/bin/python scripts/smoke_test.py --engine sglang
```

The results are written to `logs/smoke-<engine>.json`, and the server output to
`logs/server-<engine>.log`. The final result JSONs are copied into [`smoke/`](smoke/).

### Launch commands that worked

**vLLM:**

```bash
VLLM_ALLOW_RUNTIME_LORA_UPDATING=True \
.venv-vllm/bin/python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen3-1.7B --port 8000 \
  --enable-lora --max-loras 8 --max-lora-rank 16 \
  --max-model-len 4096 --gpu-memory-utilization 0.70 --seed 1234
# register:  POST /v1/load_lora_adapter {"lora_name": "lora0", "lora_path": "/abs/path/adapters/lora0"}
# request:   POST /v1/completions {"model": "lora0", ...}
```

**SGLang:** this needs a CUDA toolkit for its JIT kernels, and there isn't one
system-wide (Problems 3–5). `smoke_test.py` builds `.cache/cuda-home-.venv-sglang/`
automatically, see `make_cuda_home()`. To launch by hand:

```bash
export CUDA_HOME=$PWD/.cache/cuda-home-.venv-sglang     # symlink tree, created by smoke_test.py
export PATH=$CUDA_HOME/bin:$PWD/.venv-sglang/bin:$PATH  # nvcc + ninja
.venv-sglang/bin/python -m sglang.launch_server \
  --model-path Qwen/Qwen3-1.7B --port 8000 \
  --enable-lora --max-loras-per-batch 8 --max-lora-rank 16 \
  --lora-target-modules q_proj v_proj \
  --context-length 4096 --mem-fraction-static 0.70 --random-seed 1234
# deterministic variant: add  --enable-deterministic-inference --chunked-prefill-size 4096
# register:  POST /load_lora_adapter {"lora_name": "lora0", "lora_path": "/abs/path/adapters/lora0"}
# request:   POST /v1/completions {"model": "Qwen/Qwen3-1.7B:lora0", ...}   <- note the "base:adapter" form
```

Both engines get the same memory fraction (0.70), context length (4096) and seed,
and both register the adapters at runtime through the HTTP API rather than at
launch. That way the load time of each adapter can be measured.

## Synthetic adapters

`scripts/make_synthetic_adapters.py` builds the base model on the `meta` device
(no weight download, no memory) to read the real `nn.Linear` shapes. It then writes
`adapter_model.safetensors` and uses PEFT's own `LoraConfig.save_pretrained` for
`adapter_config.json`.

- `--rank {8,16,64}`, `--targets qv|all-linear|<comma list>`, `--alpha` (default 2·rank), `--b-std`, `--seed` (adapter *i* uses seed+*i*), `--dtype`.
- PEFT initialises lora_B to zero, which makes an adapter a no-op. Here A ~ N(0, 1/fan_in) and B ~ N(0, b_std²) with b_std = 0.02, so every adapter actually changes the model.
- Qwen3-1.7B, rank 16, q+v: 56 target layers (q_proj 2048→2048, v_proj 2048→1024 because of GQA), 112 tensors, 6.1 MiB per adapter, bf16.
- Checked against HF transformers + PEFT 0.22 before testing any engine. The adapters load with no missing or unexpected keys. The PEFT greedy outputs for base, lora0 and lora1 match vLLM token for token. At b_std 0.02 the text stays coherent but differs.

## What the smoke test checks

`scripts/smoke_test.py` uses only the standard library, so either venv can run it.
It does the following:

1. Records idle GPU memory, then launches the server in its own process group.
2. Waits for `/v1/models`, then loads all 8 adapters one at a time with the
   runtime API, timing each HTTP call.
3. Sends 3 base requests and 1 request per adapter: same prompt, `max_tokens=32`,
   `temperature=0`, `seed=1234`, `logprobs=1`.
4. Checks the results:
   - base requests 2 and 3 must match (warm vs warm)
   - base request 1, a prefix-cache miss, is compared with them and reported
   - each adapter must change the text **or** shift the token logprobs by more than
     `max(0.02, 3 × the largest base-vs-base drift)`
5. Shuts down: SIGINT to the process group, then SIGTERM and SIGKILL only if
   needed, and records GPU memory afterwards.

### Per-adapter results (final runs)

`text≠` means the 32 greedy tokens differ from the base output. `Δlp` is the
largest change in a chosen token's logprob against the base, over the shared
greedy prefix.

| adapter | vLLM text≠ / Δlp | SGLang text≠ / Δlp | SGLang deterministic text≠ / Δlp |
|---|---|---|---|
| lora0 | yes / 1.43 | yes / 1.48 | yes / 1.40 |
| lora1 | yes / 0.72 | yes / 0.71 | yes / 0.66 |
| lora2 | yes / 2.30 | yes / 2.29 | yes / 2.24 |
| lora3 | yes / 2.25 | yes / 2.16 | yes / 2.12 |
| lora4 | yes / 1.85 | yes / 1.86 | yes / 1.83 |
| lora5 | yes / 1.50 | yes / 1.49 | yes / 1.39 |
| lora6 | yes / 2.27 | yes / 2.25 | yes / 2.21 |
| **lora7** | **no** / 0.31 | **no** / 0.41 | **no** / 0.35 |
| base drift (warm–warm / cold–warm) | 0.0 / 0.0 | 0.0 / 0.085 | 0.0 / 0.0 |

The decoded text agrees across engines. In the matched run, 7 of 8 SGLang adapter
outputs were identical to vLLM's. lora3 differs only in where a degenerate
"1. 2. 3." loop breaks.

**lora7 does not change the 32-token text on either engine.** It is applied: PEFT
shows the same thing, identical text with a 0.30 logprob shift. A mild random
adapter simply doesn't move any argmax on this prompt. That's why the test checks
logprobs and not only text (Problem 8).

### GPU memory

All numbers come from `nvidia-smi` total "used", with the engine's share taken as
the change from the idle reading. WSL can't report memory per process. The Windows
desktop's own usage moved between 0.5 and 2.6 GB during these runs, so treat
each number as ±1 GB.

| | vLLM | SGLang default | SGLang deterministic |
|---|---|---|---|
| total used when ready / idle before launch | 12,958 / 1,591 MiB | 13,740 / 2,019 MiB | 15,062 / 1,651 MiB |
| engine delta (when ready) | **~11.4 GB** | **~11.7 GB** | **~13.4 GB** |
| weights (from the engine log) | 3.56 GiB | 3.28 GB | 3.28 GB |
| KV cache (from the engine log) | 6.29 GiB, 58,880 tokens | 6.86 GB, 64,209 tokens | 6.86 GB, 64,209 tokens |
| CUDA graphs | 0.59 GiB | ~0.37 GB | — |
| loading 8 adapters (rank 16, q+v) | +0 MiB measurable | +0 MiB measurable | +0 MiB measurable |

Both engines pre-allocate up to the memory fraction I gave them (0.70), so the
delta reflects that flag rather than what the engines need. The adapter slots are
part of that up-front allocation, which is why loading adapters adds nothing
measurable.

## Problems hit, and how they were fixed

### 1. vLLM crashed at startup: `Python.h: No such file or directory`

**Symptom:** the engine core died during `determine_available_memory`. Triton
JIT-compiles its `driver.c` helper with gcc and needs the Python headers. Ubuntu's
`/usr/bin/python3.12` has none, because `python3.12-dev` isn't installed.
`--enforce-eager` would not have helped, since vLLM's LoRA kernels are Triton too.

**Fix:** recreate both venvs on a uv-managed CPython 3.12.16, installed inside the
repo with `UV_PYTHON_INSTALL_DIR=.cache/uv-python`; it ships its headers. The
alternative, `sudo apt install python3.12-dev`, wasn't needed, so I didn't ask for sudo.

### 2. SGLang crashed at import: `deep_gemm` `assert cuda_home is not None`

**Symptom:** SGLang probes DeepGEMM's SM120 APIs at import time. `import deep_gemm`
asserts that a CUDA toolkit exists, and SGLang's SM120 probe only catches
`ImportError/OSError/RuntimeError`, not the `AssertionError`.

**Fix:** the CUDA_HOME from Problem 5 resolves this without changing any SGLang
setting. As a first step I set `SGLANG_ENABLE_JIT_DEEPGEMM=0`, which also works
because DeepGEMM is FP8-only and unused for a bf16 model. The final runs don't need it.
*This looks like a bug worth reporting upstream: the SM120 probe should catch AssertionError.*

### 3. SGLang: FlashInfer JIT had no `nvcc` or `ninja`

**Symptom:** `Could not find nvcc and default cuda_home='/usr/local/cuda' doesn't exist`.
FlashInfer 0.7.2 has no prebuilt bf16/head-dim-128 prefill kernel for sm_120, so it
JIT-compiles one when CUDA graphs are captured. After nvcc was found, `ninja` was
missing. Then SGLang kills its whole process tree with SIGKILL, so the harness only
sees **exit −9**, which looks like the OOM killer but isn't.

**Fix:** the pip `cuda-toolkit` wheels in the SGLang venv already include nvcc under
`site-packages/nvidia/cu13/`. The harness points `CUDA_HOME` at it and puts the
venv's `bin/` on PATH, which is the same as activating the venv, so `ninja` is found.

### 4. SGLang: `CUDA compiler and CUDA toolkit headers are incompatible`

**Symptom:** every FlashInfer `.cu` failed in CCCL's version check. **Cause:**
`humming-kernels[cu13]` requires `nvidia-cuda-nvcc` with no version pin, so the
resolver installed nvcc 13.5.37. torch pins `cuda-toolkit==13.2.2`, but not its
`[nvcc]` extra, so cudart and its headers stayed at 13.2.86.

**Fix:** also install `cuda-toolkit[nvcc]==13.2.2`, which pins nvcc, crt and nvvm to
13.2.86. The vLLM venv had the same latent mismatch (nvcc 13.5.37 vs cudart 13.2.75)
but never invoked nvcc, so it never failed. I pinned it anyway
(`cuda-toolkit[nvcc]==13.2.1`) and re-ran the vLLM test, which still passes. Both
pins are in `scripts/setup_envs.sh`.

### 5. SGLang: link errors `cannot find -lcudart` / `-lcuda`

**Symptom:** FlashInfer, then SGLang's own tvm-ffi JIT kernels, link with
`-L$CUDA_HOME/lib64 [-L…/lib64/stubs] -lcudart [-lcuda]`. The pip wheels use `lib/`,
ship only `libcudart.so.13` (no unversioned `.so`), and include no `libcuda` stub.
On WSL the driver's `libcuda.so` is in `/usr/lib/wsl/lib`.
`FLASHINFER_EXTRA_LDFLAGS` fixed FlashInfer, but sgl-kernel's JIT ignores it.

**Fix:** `make_cuda_home()` in `smoke_test.py` builds
`.cache/cuda-home-.venv-sglang/`, a symlink tree with the standard toolkit layout:
`bin`, `include`, `nvvm`, and `lib64/*` from the wheel, plus `lib64/libcudart.so →
libcudart.so.13` and `lib64/stubs/libcuda.so → /usr/lib/wsl/lib/libcuda.so`. Every
JIT system then works unmodified. The compiled `.so` files still depend on the
versioned soname, so runtime library resolution doesn't change.

### 6. Caches leaking outside the repo

`~/.cache/{uv,flashinfer,sglang}` were created before the right variables were
set. The causes: a `uv python list` run before `env.sh` existed; an import check
run without sourcing `env.sh`; and SGLang ignoring `XDG_CACHE_HOME`. SGLang needs
**both** `SGLANG_CACHE_DIR` and `SGLANG_JIT_CACHE_DIR`; the JIT cache doesn't follow
the first. All three directories were created in this session, contained only
caches, and were deleted. `env.sh` now sets every variable, and the final runs left
`~/.cache` untouched.

### 7. SGLang: greedy decoding is not run-to-run deterministic by default

**Symptom:** in the first SGLang run that passed startup, the base output was
*": 1) the system is composed of multiple independent components…"*. That is word
for word the lora2 output, and a repeated base request gave different text. It
looked like adapter weights leaking into base requests.

**What it isn't:** adapter leakage. The drift shows up with no adapter ever loaded.
Base requests sent after adapter requests match the other base requests, and the
adapter outputs themselves match vLLM's. It is also **not the radix cache**. My
first guess was cache-miss vs cache-hit kernel paths, since request 1 was the odd
one in two runs. But with `--disable-radix-cache`, request 3 drifted by 0.090 nats
instead, so I dropped that explanation. The "same as lora2" match is a near-tied
token a few positions in ("need" vs "system"). Base and lora2 then follow the same
greedy continuation.

**What it is:** for identical sequential greedy requests, SGLang 0.5.23 with
`--enable-lora` on this setup gives chosen-token logprobs that vary by up to
**~0.085–0.09 nats** between requests. That is occasionally enough to flip a token
within 32. Which request is the odd one changes from run to run. **I did not
find the root cause.**

**Mitigation:** `--enable-deterministic-inference`, which also requires
`--chunked-prefill-size 4096` on this GPU or SGLang refuses to start, makes it
bit-exact: 0.0 drift, and the run passes. It costs: PyTorch sampling backend, no
radix cache with FlashInfer, and ~1.7 GB more GPU memory. vLLM 0.34 is bit-exact
with its default settings, prefix caching included.

**Why it matters:** any harness check that compares outputs across engines or runs
needs a tolerance, or SGLang must run in deterministic mode, which changes the
configuration being measured. The raw JSON from the run that showed the flipped
token was accidentally deleted while I re-ran things. The texts quoted above are
from the session output. The no-radix run (`smoke/smoke-sglang_noradix.json`) shows
the drift again.

### 8. The text-only check produced a false failure

**Symptom:** vLLM's first passing launch marked lora7 as "same as base".
**Cause:** lora7 is applied, as shown by HF PEFT's identical text and 0.30 logprob
shift, but doesn't change any argmax on this prompt. **Fix:** the test asks for
`logprobs=1` and also accepts an adapter whose logprob shift is above
`max(0.02, 3 × base drift)`. Text differences are still reported per adapter. I did
not change seeds or adapter strength to get the test to pass.

### 9. SGLang routes `model: "lora0"` to the base model with no error

SGLang chooses an adapter only when `model` contains a `:`, as in
`"Qwen/Qwen3-1.7B:lora0"`, or through an explicit `lora_path` field. I read the
source (`serving_base._parse_model_parameter`): a bare adapter name, which is
vLLM's convention, has no `:`, so it returns "no adapter" and the request is
served by the base model **without any error**. The harness uses the `base:adapter`
form for SGLang. A benchmark that reuses vLLM-style request bodies would silently
measure the base model.

### 10. Smaller things

- **SGLang exits with code 1 on SIGINT.** It prints KeyboardInterrupt/CancelledError
  tracebacks, then "Finished server process" and its own `kill_process_tree`. All
  processes go away within a second and memory is released. vLLM exits 0.
- **SGLang's first adapter load after a fresh JIT cache took 2.9 s**, compared with
  25 ms later. A benchmark should warm up before it measures load latency.
- **SGLang's LoRA kernels are untuned for these shapes on sm_120.** The log says
  `LoRA shrink (K=2048, R=16): no tuned config, using defaults`, and the same for
  expand. SGLang's decode CUDA graphs were captured only for batch sizes [1, 2, 4, 8].
  Both matter for throughput numbers later.
- **The first startups were slow:** vLLM 142 s (torch.compile and CUDA-graph
  capture), SGLang 77 s (FlashInfer JIT). With caches warm, both start in 24–39 s.
- **The WSL driver reports `NVMLError_NotSupported`** for Confidential Computing
  state. Harmless.
- **One harness mistake I made:** a throwaway shell probe started SGLang through
  `setsid … &`. `$!` was the forking `setsid` wrapper, so `kill -INT -$!` hit
  nothing, and two servers were briefly running at once. I found them by process
  group and stopped them with SIGINT, and GPU memory went back to baseline.
  `smoke_test.py` itself uses `Popen(start_new_session=True)` and was never affected.

## Not done or not working

- I don't know what causes the SGLang nondeterminism (Problem 7). I have a
  mitigation, not an explanation.
- I only tested rank 16 with q+v targets on the engines. The generator supports
  rank 8 and 64 and all-linear targets, but those weren't run against either engine.
- Everything was single-request and sequential. Mixed-adapter batches, concurrency
  and adapter eviction (more adapters than `--max-loras` slots) are untested.
