# multi-lora-bench — design and conventions

This file is the source of truth for how the harness measures things. Later
sessions should read it before changing anything under `bench/`, and should
update it whenever a convention changes, giving the date and the reason.

## Stages

| Stage | Hardware | Purpose | Numbers usable in the paper? |
|---|---|---|---|
| 0 | WSL2 debug box, RTX 5080 16 GB, shared with a Windows desktop | debug the full pipeline on a small model | **never** |
| 1+ | dedicated datacenter GPUs | real measurements | yes, if every validity gate passes |

Stage-0 output exists to find bugs. It goes in `SMOKE.md`, `STAGE0.md` and
`results/`, and is never quoted as a result.

## Repository layout

```
bench/loadgen/      open-loop generator: arrivals, adapter sampler, prompts, client, run validation
bench/engines/      engine abstraction (launch / health / register adapters / shutdown) + normalized config
bench/correctness/  teacher-forced logprob checks against HF PEFT
bench/goodput.py    goodput search over request rate
scripts/            adapter generator, env setup, Task-1 smoke test
tests/              unit tests (pytest; no GPU and no server needed)
docs/DESIGN.md      this file
results/            immutable run outputs (see "Results")
```

There are three virtualenvs, all built with uv on in-repo CPython 3.12. They are
never merged, because the engines' dependencies conflict.

- `.venv-vllm`: the vLLM server only.
- `.venv-sglang`: the SGLang server only.
- `.venv-bench`: the client side, which is the load generator, the tests, and the
  HF/PEFT reference model. It never imports an engine; it starts each engine as a
  subprocess using that engine's own venv.

Before anything else, `source env.sh`. It points every cache into `./.cache`.

## Results are immutable

- Every run writes to a new directory, `results/<UTC timestamp>_<engine>_<tag>/`.
  The directory is created with `exist_ok=False`, and every file in it is opened
  in exclusive-create mode (`"x"`). A collision is an error.
- **Nothing under `results/` is ever deleted or overwritten. That includes failed,
  invalid and aborted runs.** An invalid run keeps its files and gets
  `"valid": false` in its `summary.json`, together with the reasons.
- Raw logs are kept: the engine server log, the per-request JSONL, the full
  config, `pip freeze` for the engine venv, and `nvidia-smi` snapshots.
- `results/` is committed to git. Adapters and caches are not.

## Load generator

### Why not inference-perf (evaluated 2026-11-24, commit `f3c0d50`)

kubernetes-sigs/inference-perf has Poisson load, trace replay and
`lora_traffic_split`. Adding an adapter sampler to it would take well under a
day: `LoadGenerator._get_lora_adapter()` is called right next to the scheduled
time. Meeting the rest of our requirements would mean replacing most of its
request path:

| requirement | inference-perf at f3c0d50 |
|---|---|
| deterministic by seed | `ConstantLoadTimer` uses an unseeded `np.random.default_rng()` (marked `# TODO`). `base_seed` defaults to the current time. |
| Gamma arrivals (CV 2, 4) | none; only constant/Poisson/trace |
| exact input length | prompts are text strings; there's no token-ID prompt path |
| exactly L output tokens | sends `ignore_eos`, but no `min_tokens` |
| SGLang adapter routing | `openai_client.py:687` sends `model=<adapter>`. SGLang 0.5.23 silently serves a bare adapter name **with the base model** (SMOKE.md, Problem 9). `SGlangModelServerClient` doesn't override this. |
| adapter registration | only checks that the names appear in `/v1/models` |
| our per-request JSONL, run invalidation, TPOT definition | it has its own reportgen and metrics schema |

We'd replace the timer, data generation, payload, client routing and reporting,
and keep only the worker dispatch loop (~150 lines) of a 45k-line multiprocess
codebase that pins `transformers==5.22.1`. So we wrote a minimal generator, which
is easier to audit.

The SGLang routing bug and the unseeded timer are worth reporting upstream.
Filing issues or PRs (Kubernetes CLA, a GitHub account) is the owner's call, so
nothing has been filed.

### Arrival timeline

Before the run starts, the generator precomputes the arrival times as offsets in
seconds from t0. It never samples at runtime.

- Inter-arrival times are drawn from **Gamma(k = 1/CV², θ = 1/(λ·k))**. The mean
  is 1/λ and the coefficient of variation is CV. **Poisson is CV = 1** (exponential
  inter-arrivals). We use CV ∈ {1, 2, 4}.
- The timeline covers the window [0, duration). We don't rescale to an exact
  count, because conditioning changes burstiness for CV ≠ 1.
- The RNG is `numpy.random.Generator(PCG64)`, seeded from the master seed through
  `SeedSequence` with a fixed stream name (`"arrivals"`).

### Open-loop dispatch and send lag

- One asyncio dispatcher walks the timeline. For each arrival it sleeps until
  about 1 ms before the scheduled time, spins for the rest, and then creates the
  request task. A request is never held back because others are in flight; that's
  what makes it open loop.
- **send time** is `perf_counter()` taken inside the request task, immediately
  before the HTTP request is issued. **send lag = send time − scheduled time.**
- **If p99 send lag is over 5 ms, the run is invalid.** The client was the
  bottleneck, so the measured latencies aren't the server's.

### Adapter sampler

The catalog is N adapter names (N ≤ 2048), in a fixed order. Popularity is
defined over *ranks*. A seeded random permutation maps ranks to adapters, so
"rank 0" isn't always `adapter-0000`.

- `uniform`: P(rank i) = 1/N.
- `zipf(alpha)`: P(rank i) ∝ (i+1)^(−α), truncated at N. α=0 is uniform.
- `drift(base, hot_set=H, replace_frac=X, period=T)`. Popularity follows `base`
  (uniform or Zipf). The *hot set* is the adapters at ranks 0..H−1. Every T
  seconds of scheduled time, round(X·H) hot ranks are chosen uniformly at random.
  The adapter at each of those ranks swaps places with a randomly chosen adapter
  from a cold rank (H..N−1). The rank popularity curve stays the same; which
  adapters are hot changes. The epoch is ⌊t_sched / T⌋.
- The sampler uses the precomputed timeline, so the whole request plan (time,
  adapter, prompt) is fixed before the run. Given the same seed and config, it's
  identical across engines and reruns.

### Prompts and output length

- Prompts are **lists of token IDs** of exactly the input length, sent to the raw
  `/v1/completions` endpoint. There's no chat template and no text round-trip.
  IDs are drawn uniformly from the tokenizer's ordinary vocabulary, excluding
  special and added tokens, with a seed. Every request gets a distinct prompt, so
  prefix sharing can't help even if caching were on.
- Every request asks for exactly **L** output tokens:
  `max_tokens = min_tokens = L`, `ignore_eos = true`. Both vLLM 0.34 and SGLang
  0.5.23 accept all three on `/v1/completions`.
- **Validity gate:** for every request, the server-reported
  `usage.completion_tokens` must equal L, and `usage.prompt_tokens` must equal the
  input length. **One mismatch makes the whole run invalid.**

### Metrics

All times are client-side `perf_counter()` values.

- **TTFT** = time of the first streamed chunk carrying generated text − send time.
- **E2E** = time the stream finished − send time.
- **TPOT = (E2E − TTFT) / (L − 1).** It is never computed from chunk timestamps,
  because engines batch several tokens into one chunk.
- Per-request JSONL record fields: `id, adapter, scheduled_s, send_s, send_lag_s,
  ttft_s, end_s, e2e_s, tpot_s, prompt_tokens, completion_tokens, http_status,
  error`. Times are seconds from t0.
- A request that errors or times out counts as an SLO miss. **Any error also makes
  the run invalid** in stage 0, because errors at stage 0 are bugs to find.

### Adapter routing per engine

- vLLM: `"model": "<adapter-name>"`.
- SGLang: `"model": "<base-model>:<adapter-name>"`. A bare adapter name is
  silently served by the base model.
- The engine abstraction owns this mapping. Request code never builds the
  `model` field itself.

## Synthetic adapters (defaults from the HF adapter census, 7,051 adapters)

- Rank set: {8, 16, 32, 64}, plus 128 in mixed catalogs. Rank 32 is the second
  most common.
- Targets: 66–75 % of public adapters target all 7 linear modules
  (`q,k,v,o,gate,up,down`), and only ~9 % target `q_proj,v_proj`.
  **The center point is all-linear, rank 16.**
- Heterogeneous rank mix for mixed catalogs: r8 12 %, r16 42 %, r32 21 %,
  r64 20 %, r128 5 %.
- Adapters on the Hub are usually stored as float32, so **the default on-disk
  dtype is float32**; bf16 is optional.
- Popularity skew: Hub download counts look closer to Zipf α 0.6–0.8 than 1.2.
  Cells run α ∈ {0.8, 1.2}.

## Engine abstraction and normalized config

`bench/engines/` defines `Engine.launch() / health() / register_adapters() /
shutdown()` for vLLM and SGLang. A single `EngineConfig` is translated to each
engine's flags:

| normalized field | vLLM 0.34 | SGLang 0.5.23 |
|---|---|---|
| `max_batch_size` | `--max-num-seqs` | `--max-running-requests` |
| `max_model_len` | `--max-model-len` | `--context-length` |
| `max_batched_tokens` (prefill chunk) | `--max-num-batched-tokens` | `--chunked-prefill-size` |
| `dtype` | `--dtype` | `--dtype` |
| prefix caching | `--no-enable-prefix-caching` (always) | `--disable-radix-cache` (always) |
| `max_loras` (distinct adapters per batch, i.e. GPU slots) | `--max-loras` | `--max-loras-per-batch` |
| `max_cpu_loras` (host-resident cap) | `--max-cpu-loras` | `--max-loaded-loras` |
| `max_lora_rank` | `--max-lora-rank` | `--max-lora-rank` |
| `lora_target_modules` | (read from adapters) | `--lora-target-modules` |
| decode CUDA-graph max batch | `--max-cudagraph-capture-size = max_batch_size` | `--cuda-graph-max-bs-decode = max_batch_size` (the prefill graph keeps SGLang's default) |
| `gpu_budget_gib`: total memory the engine may hold | `--gpu-memory-utilization = B' / total_GPU` (a per-instance cap) | `--mem-fraction-static = B' / free_at_launch` |

- **The knobs don't cover the same memory, so the budget is calibrated.**
  SGLang's `mem_fraction_static` covers weights, the KV pool and the LoRA pool,
  as a fraction of the free memory SGLang sees at launch. The CUDA context, CUDA
  graphs and activations are extra, about 1.9 GiB on stage 0. With `B' = B`,
  SGLang used 11.95 GiB against a 10 GiB budget. vLLM's utilization cap lands
  within 0.25 GiB. `Engine.launch_calibrated()` measures the footprint at ready
  (the `nvidia-smi` used delta from before launch). If it misses B by more than
  0.35 GiB, it sets `B' ← B' − error` and relaunches, at most twice. Every
  attempt is recorded in `engine.json["calibration"]` with its own server log.
  Adapter registration doesn't change GPU memory on either engine, because LoRA
  slots are preallocated. The delta is still checked after registration.
- On WSL the delta can include desktop drift. The harness records GPU usage
  before launch and after shutdown, so drift is visible. Stage-0 memory numbers
  are indicative only.
- **KV cache left after adapters are loaded**: read from each engine after
  registration. vLLM: `num_gpu_blocks × block_size` from its log or `/metrics`.
  SGLang: `max_total_num_tokens` from `/get_server_info`. Recorded in tokens and GiB.
- Performance is measured in each engine's **normal (non-deterministic)** mode.
  SGLang's `--enable-deterministic-inference` is used only as a reference inside
  the correctness check.

## Correctness check (`bench/correctness/`)

The question: does each engine apply the *right* adapter, within that engine's
own numerical noise?

1. **Teacher-forced prefill check.** For fixed token sequences, request
   per-position logprobs from the engine (vLLM: `prompt_logprobs`; SGLang:
   `/generate` with `return_logprob`, `logprob_start_len=0`). Compare them with HF
   transformers + PEFT computing log-softmax on the same tokens in **float32**,
   with the adapter merged on the fly. Statistic: the mean and max of
   |Δ logprob| over the scored positions.
2. **Noise floor, per engine.** Base model, engine vs HF: the engine's numerical
   error with no adapter involved. Base model, engine vs itself over repeated
   requests: run-to-run nondeterminism. tolerance =
   `max(k × noise_floor, abs_min)`, measured separately for each engine.
3. **Negative control.** Score adapter A on the engine and compare it with HF's
   adapter B. It **must fail**, by a clear margin. A check that can't tell the
   wrong adapter from the right one proves nothing.
4. **Mixed batches.** Many requests for different adapters, plus base requests,
   all in flight at once. Every one must pass against its own HF reference. This
   covers both prefill (teacher-forced) and decode: greedy generation with
   logprobs, then rescored by HF teacher forcing on the same generated tokens.
5. SGLang is checked in normal mode, plus deterministic mode as a reference.

## Goodput

- One **cell** = engine × model × adapter catalog × sampler × arrival process ×
  (input length, L) × EngineConfig.
- A request **meets the SLO** if TTFT ≤ 1 s and TPOT ≤ 50 ms (both configurable),
  and its completion token count is exactly L.
- **Goodput** = the highest request rate at which at least 95 % of scheduled
  requests meet the SLO. Found by a bracketing search (doubling until a probe
  fails), then bisection to a relative precision.
- Each probe is a full open-loop run, 90 s in stage 0, followed by a drain.
  Every probe must pass the validity gates. An invalid probe is reported as
  invalid and is never counted as an SLO pass or fail.
- The server stays up across the probes of one search, so adapter caches carry
  over between probes. This is stated in the results.

## Seeds

There is one master seed per run. Every stream (arrivals, adapter sampler, rank
permutation, drift, prompts) gets its own `SeedSequence` child, keyed by a fixed
name. Changing one stream's parameters doesn't change the others.
