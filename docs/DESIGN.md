# multi-lora-bench — design and conventions

This file is the source of truth for how the harness measures things. Later
sessions should read it before changing anything under `bench/`, and should
update it whenever a convention changes, giving the date and the reason.

## Direction (changed 2026-11-25, Task 5)

The paper is now about **what "vLLM" means as a multi-LoRA baseline**. The companion literature study
found five configurations behind the same name in 27 papers. The paper measures how much the choice
changes results on identical workloads, re-baselines 2–3 published headline speedups where the code
runs, and ships the workload package and the adapter census. Configurations, sources and release
compatibility are in `docs/BASELINES.md`; the decisions are C29–C34 in DECISIONS.md.

- The slot-versus-KV sweep is now a **replication and extension of CLIMB** (ICML 2026, the "LoRA
  residency cliff"), and is cited as such.
- vLLM's `/metrics` series growth (C26) is a cited caveat, not a finding.
- Generic benchmarking pitfalls are covered by arXiv 2507.09019, 2605.24217 and 2611.05991; we cite
  them and don't claim them.
- Dropped: the leaderboard, LMDeploy and TensorRT-LLM. SGLang stays as one reference point.
- First step: a go/no-go pilot on stage 0 (`matrices/pilot.yaml`, PILOT.md). GO if the spread between
  configurations is ≥ 1.3× somewhere in the matrix.

## Stages

| Stage | Hardware | Purpose | Numbers usable in the paper? |
|---|---|---|---|
| 0 | WSL2 debug box, RTX 5080 16 GB, shared with a Windows desktop | debug the full pipeline on a small model | **never** |
| 1+ | dedicated datacenter GPUs | real measurements | yes, if every validity gate passes |

Stage-0 output exists to find bugs. It goes in `SMOKE.md`, `STAGE0.md` and
`results/`, and is never quoted as a result.

## Repository layout

```
bench/loadgen/      arrivals, sampler, prompts, runner (asyncio client), sharded (multi-process client),
                    nullserver (CPU stub engine for client tests)
bench/engines/      Engine abstraction + vLLM/SGLang adapters, normalized config, memory arms, calibration
                    (+ calib_cache), /metrics scraper (separate process), adapter-applied assertion (checks);
                    baselines (Task 5): vllm.py native|base, pool.py merged|swap, swap_proxy.py (launcher + router)
bench/matrix.py     YAML matrix runner: checkpoint/resume, probe reuse, deadline, guard, adapter checks
bench/goodput.py    coarse search + dense design;  bench/stats.py  isotonic fit, crossing, block bootstrap
bench/guard.py      foreign-load guard;  bench/correctness/  teacher-forced check vs HF PEFT
bench/cell.py       older single-cell CLI (load | goodput)
bench/loadgen/closed.py  closed-loop throughput at fixed concurrency (Task 5 pilot)
scripts/            adapter generator, make_merged.py (merged checkpoints for merged/swap), env setup,
                    repro/ (engine behaviour), analysis/ (reports, client capacity, pilot_report.py),
                    stage1/ (provision, preflight, catalogs, matrices, estimate)
tests/              unit tests (pytest; no GPU and no server needed)
matrices/           cell lists (*.yaml) and append-only checkpoint logs (*.events.jsonl)
calib/cache.jsonl   calibration cache (append-only)
docs/               DESIGN.md (this file), DECISIONS.md, HANDOFF.md, BASELINES.md, upstream/ (issue drafts, not filed)
results/            immutable run outputs (see "Results")
```

There are three virtualenvs, all built with uv on in-repo CPython 3.12. They are
never merged, because the engines' dependencies conflict.

- `.venv-vllm`: the vLLM server only.
- `.venv-sglang`: the SGLang server only.
- `.venv-bench`: the client side, which is the load generator, the tests, and the
  HF/PEFT reference model. It never imports an engine; it starts each engine as a
  subprocess using that engine's own venv.
- Pinned older engine releases (Task 5): `.venv-vllm-<version>` (git-ignored), lockfile
  `env/vllm-<version>.lock.txt`, selected per cell with `engine_config: {engine_venv: ...}`.
  0.9.0.1 is on CPython 3.11 with torch 2.7.0+cu128; 0.29.0 on 3.12. See BASELINES.md.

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
- Request bodies are built inside the request task, so large plans stay small in memory. Python GC
  stays enabled, with `gc.freeze()` before dispatch (C25).
- **Nothing CPU-heavy may run in the load-generator process.** The engine `/metrics` scraper runs in
  a separate process (C26). Parsing vLLM's 2.8 MB `/metrics` in-process held the GIL ~27 ms per
  second and caused the long-probe send-lag failures.

### Sharded client (`bench/loadgen/sharded.py`)

- `run_sharded(spec, catalog, vocab, url, model_field, n_shards)`. Every shard process rebuilds the
  same full plan from the seed and keeps requests with `id % n_shards == shard`, so the shards share
  one timeline and each is a thinned copy of the same arrival process. They share one absolute t0
  (`perf_counter()` is CLOCK_MONOTONIC, system-wide on Linux). Records are merged by id.
- **Send-lag gate per shard**: the run is invalid if *any* shard's p99 send lag exceeds 5 ms, as well
  as globally.
- **Measured client capacity** (null server: 8 processes, TTFT 50 ms, 10 ms per token, 128 output
  tokens, 512-token prompts, Zipf over 128 adapters; 24-vCPU WSL2 box;
  `scripts/analysis/client_capacity.py`): see `results/*_null_client-capacity/capacity.json` and
  HANDOFF.md. Highest rate inside the gate (×1.5 ramp, 10–20 s steps): **1 shard 253 req/s,
  2 shards 450, 4 shards 1,012, 8 shards 1,012** (the next step, 1,519, fails). With 8 shards the
  8 null-server processes and the client compete for 24 vCPUs. The null server's TTFT stayed at
  51–59 ms, so it was not the limit on its own. Use ≥ 4 shards above ~200 req/s, and re-measure on
  the target VM (`client_capacity.py`) before trusting rates above ~1,000 req/s.
  Spawned shards and servers need the script's `if __name__ == "__main__"` guard. Without it every
  child reran the script, and the parent hung on a pipe; shards now also have a receive timeout.

### Adapter sampler

The catalog is N adapter names (N ≤ 1,048,576; the limit was 2,048 until pilot P0, 2026-12-22, `docs/P0.md`), in a fixed order. Popularity is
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
- **First token:** every chunk carries `continuous_usage_stats`. A request whose first content chunk
  reports more than one token is counted, and its TTFT is overstated (conservative). A probe is
  invalid if more than 1 % of its requests do (C23). vLLM coalesces 0.2–2 % of requests near the knee.

### Metrics

All times are client-side `perf_counter()` values.

- **TTFT** = time of the first streamed chunk with choices − **scheduled** send time (since Task 3; before
  that it was measured from the actual send time, which is still recorded as `ttft_from_send_s`).
  Each chunk carries `continuous_usage_stats`; a probe is invalid if any first content chunk reports
  more than one completion token, so TTFT is the first token.
- **E2E** = time the stream finished − scheduled send time.
- **Inter-token gaps**: the p99 and maximum gap between content chunks after the first, per request.
- **SLO failure term** per request: `ttft`, `tpot`, `both`, `error` or `length`.
- **Stationarity** over 10 s windows (DECISIONS.md C17). **Attainment by popularity bucket**: head =
  the top ranks carrying the first 50 % of traffic mass, tail = ranks beyond 90 %, middle in between.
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

- **The budget is calibrated on the loaded peak** (owner decision D2 in docs/DECISIONS.md). On
  every launch attempt, the cell runner registers the catalog and sends a high-water burst
  (`bench/cell.py:high_water`). The footprint used for calibration is the peak total GPU memory
  during and right after that burst, minus the pre-launch reading. If it misses B by more than
  0.35 GiB, the knob is shifted and the engine relaunched. The guard reference is taken after the
  burst. **The goodput searches of 2026-11-24 20:17–21:00 PST ran before this rule, calibrated at
  ready: under load SGLang held ~11.7 GiB and vLLM ~10.4 GiB, about 1.3 GiB more for SGLang.**
  The correctness check and the reproduction scripts still calibrate at ready (DECISIONS.md C4).
- **The knobs don't cover the same memory, so the budget is calibrated.**
  SGLang's `mem_fraction_static` covers weights, the KV pool and the LoRA pool,
  as a fraction of the free memory SGLang sees at launch. The CUDA context, CUDA
  graphs and activations are extra, about 1.9 GiB on stage 0. With `B' = B`,
  SGLang used 11.95 GiB against a 10 GiB budget. vLLM's utilization cap lands
  within 0.25 GiB. `Engine.launch_calibrated()` measures the footprint at ready
  (the `nvidia-smi` used delta from before launch). If it misses B by more than
  0.35 GiB, it shifts the knob (first step `−error`, then a secant with the slope clamped to [0.5, 3];
  C13) and relaunches, at most four times. A hit in `calib/cache.jsonl` (keyed by engine version,
  GPU, model, arm, slots, rank, batch, length, budget and workload) starts from the cached
  adjustment, so a known configuration usually needs one launch. Every
  attempt is recorded in `engine.json["calibration"]` with its own server log.
  Adapter registration doesn't change GPU memory on either engine, because LoRA
  slots are preallocated. The delta is still checked after registration.
- vLLM's default extensible KV cache is sized from memory that's actually free
  after graph capture. With the same knob, KV capacity therefore changes from
  launch to launch: 48,128 vs 50,176 tokens on stage 0. KV is read back after
  every launch and recorded.
- On WSL the delta can include desktop drift. The harness records GPU usage
  before launch and after shutdown, so drift is visible. Stage-0 memory numbers
  are indicative only.
- **KV cache left after adapters are loaded**: read from each engine after
  registration. vLLM: `num_gpu_blocks × block_size` from its log or `/metrics`.
  SGLang: `max_total_num_tokens` from `/get_server_info`. Recorded in tokens and GiB.
- Performance is measured in each engine's **normal (non-deterministic)** mode.
  SGLang's `--enable-deterministic-inference` is used only as a reference inside
  the correctness check.

## Adapter cache semantics and equalized knobs (Task 3, 2026-11-25)

**What "16 slots" means.** Each engine has two adapter tiers. Both are set equal:

| tier | vLLM 0.34 | SGLang 0.5.23 | our setting |
|---|---|---|---|
| GPU-resident adapters = max distinct adapters in one batch | `--max-loras` (default 1). Preallocated GPU buffers at `max_lora_rank`; LRU | `--max-loras-per-batch` (default 8). Preallocated GPU memory pool at `max_lora_rank`; `--lora-eviction-policy lru` (default) | **16** in both |
| Host-resident adapters (CPU memory); a miss here reloads from disk | `--max-cpu-loras` (**default = max_loras**, so with a 128-adapter catalog most misses would go to disk); LRU | `--max-loaded-loras` (default unset: everything registered stays loaded) | **128 = catalog size** in both (confirmed in every recorded launch command) |

A request whose adapter is not GPU-resident waits until a slot frees and the adapter is copied host →
GPU. Both engines admit at most 16 distinct adapters into a running batch. The matrix runner records a
simulated LRU miss count over the arrival sequence, and vLLM's `running_lora_adapters` metric, as the
slot-churn signal (adapter loads per second).

**Non-LoRA knobs: equalized, with each engine's default on this box.**

| knob | vLLM default | SGLang default | ours (both) |
|---|---|---|---|
| max running requests | `--max-num-seqs` 128 | `--max-running-requests` unset (derived from KV) | 64 |
| prefill tokens per step | `--max-num-batched-tokens` 2048 | `--chunked-prefill-size` 2048, `--max-prefill-tokens` 16384 | 2048 / 2048 |
| decode CUDA graph batch sizes | `--max-cudagraph-capture-size` 512 (70 FULL + 102 PIECEWISE shapes) | `--cuda-graph-max-bs-decode` unset → captured [1, 2, 4, 8] | up to 64 |
| scheduling policy | `fcfs` | `fcfs` | fcfs (both defaults) |
| prefix caching | on | radix cache on | off |
| max model length | model max (40,960) | model max | 2048 |
| dtype / seed | auto / 0 | auto / random | bf16 / 0 |

**Not equalized, recorded:** vLLM's V1 scheduler always mixes prefill chunks and decodes in one step;
SGLang's `--enable-mixed-chunk` is off by default. That is part of each engine's scheduler design and
is kept at the default (DECISIONS.md C18). Prefill CUDA graphs are left at SGLang's default.

## Memory arms (Task 3, item 5)

Every cell sets `engine_config.memory_arm`:

- **`equal_kv` (primary).** Identical KV capacity in tokens. vLLM: `--kv-cache-memory-bytes =
  kv_tokens × bytes/token` (this also disables the extensible KV cache). SGLang: `--max-total-tokens =
  kv_tokens`. The cell fails if either engine reports a KV capacity more than 1 % away from the target.
  The loaded footprint is still measured (high-water) and recorded.
- **`equal_knob`.** The same fraction value in both knobs: `gpu_memory_utilization =
  mem_fraction_static = B / total`. No calibration. The two knobs cover different memory (see above).
- **`equal_loaded`.** The stage-0 method: the budget is calibrated so the loaded peak ≈ B.

KV usage is scraped from each engine's `/metrics` during every probe (`engine_metrics.json`). This
shows whether KV capacity is binding at all.

## Known engine behaviour used as a control

vLLM's LoRA requests are not run-to-run deterministic because of the split-K `tl.atomic_add`
accumulation in its LoRA shrink kernel. This was seen here (STAGE0.md E1) and, per the stage-0
reviewers, has been published as arXiv:2611.10334 and as a NeurIPS 2026 workshop poster. (Claude has
not read either; the citation is the reviewers'.) `VLLM_BATCH_INVARIANT=1` is kept as a control arm in
the correctness check.

## Correctness check (`bench/correctness/`)

The question: does each engine apply the *right* adapter, within that engine's
own numerical noise? The check is `bench/correctness/check.py`. Its docstring
gives the exact definitions.

- **Inputs:** 4 fixed passages (3 prose, 1 code), and 8 adapters: 4 all-linear
  rank-16 adapters plus one each at ranks 8, 32, 64 and 128 from the
  census-mix catalog. There's also a deliberately wrong adapter, **alpha×2**:
  the same weights with `lora_alpha` doubled, which mimics a scaling bug.
- **Engine side:** teacher-forced per-token logprobs (vLLM `prompt_logprobs`;
  SGLang `/generate` with `return_logprob` and `logprob_start_len=0`). Every
  (passage, adapter-or-base) pair is scored isolated **twice**, for noise, and
  once more with all of them in flight together (**mixed batch**, ×2 copies,
  shuffled). Greedy decode of 32 tokens with per-token logprobs, isolated and
  mixed.
- **Reference:** HF transformers + PEFT in **float32**, computed after the
  engine has shut down. It's also computed in bfloat16, and that result is
  reported only as a reference for how far a correct bf16 implementation can drift.
- **Prefill statistic: the adapter delta.** δ(a) = lp(a) − lp(base), on the same
  tokens. residual = mean_t |δ_engine(a) − δ_HF(a)|. The delta cancels the
  engine's common-mode bf16 error on the base model. Without it, that error
  (≈0.06 nats) swamps weak adapters, and the first version of the check let
  9/64 negative controls through.
- **Primary criterion (C16): separation** = closest decided wrong / worst correct ≥ 2, and every
  correct item is closest to its own reference. The tolerance below is secondary but must also hold.
- **Adversarial noise:** 10 rounds in which every target is in flight with 32 random filler
  requests, giving 10 repeats per target. Its maximum enters the noise floor.
- **Control arms:** vLLM `VLLM_BATCH_INVARIANT=1`, and SGLang `--enable-deterministic-inference`.
- **Per-engine tolerance** = `max(k × max(engine repeat noise of δ, engine
  base-model error vs HF fp32), abs_min)`, with k = 3 and abs_min = 0.005.
- **Pass criteria for every correct item:** the residual is ≤ tolerance, **and**
  the closest HF reference among all adapters and the base is its own adapter
  (identity).
- **Negative controls must exceed the tolerance:** δ_engine(a) against HF's
  *other* adapter; δ_engine(a) against the base model (that is, the adapter has
  an effect at all); and the alpha×2 adapter against the correct HF adapter.
- **Power check:** a negative control on a pair whose effect size mean|δ_HF| is
  below 2 × tolerance can't be decided. It's reported as `underpowered`, never
  as a pass. On stage 0 every underpowered pair is on the code passage, which
  the model predicts almost perfectly.
- **Decode statistic:** each request generates different tokens, and there's no
  engine base score on those tokens, so the comparison is absolute: mean_t
  |lp_engine − lp_HF(a)| over generated tokens. The tolerance comes from the
  engine's base-model error and repeat noise, with the same identity requirement.
- SGLang is checked in normal mode, and in `--enable-deterministic-inference`
  mode as a reference. Performance is always measured in normal mode.
- `--from-run <dir>` re-analyses saved engine logprobs into a **new** results
  directory, without launching an engine.

## Goodput

- One **cell** = engine × model × adapter catalog × sampler × arrival process ×
  (input length, L) × EngineConfig.
- A request **meets the SLO** if TTFT ≤ 1 s and TPOT ≤ 50 ms (both configurable),
  and its completion token count is exactly L.
- **Goodput** = the highest request rate at which at least 95 % of scheduled
  requests meet the SLO. Found by a bracketing search (doubling until a probe
  fails), then bisection to a relative precision.
- Each probe is a full open-loop run followed by a drain. Every probe must pass the validity
  gates. An invalid probe is reported as invalid and is never counted as an SLO pass or fail.
  A valid but **non-stationary** probe counts as a fail in a search (C17, C21).
- **Coarse search** (90 s probes) brackets the knee. **90 s probes overstate goodput by ~1.5–2 %**
  (STAGE0B item 6), so goodput is reported from the **dense design**: 5 rates in 3 % steps around
  the bracket, 3 repeats each in randomized order, 300 s probes with the first 60 s excluded,
  isotonic fit, the 95 % crossing, and a 10 s-block bootstrap 95 % interval, plus the full curve
  and the repeat spread.
- **Cold catalog (C22, default):** after warmup, one untouched probe (90 s at the cell's first rate)
  is reported separately as the cold-catalog number. Then every catalog adapter gets one request
  before any scored probe.
- The server stays up across the probes of one cell, so adapter caches carry over between probes.
- **Search below the lower bound (C32, Task 5).** If the first probe fails, the search halves the rate
  until a probe passes, down to `min_rate` (default lo/64); below that, goodput is reported as "below
  the floor rate". Probes last at least `min_requests / rate` s.
- **Drain timeouts (C31).** A request unfinished at the drain timeout fails the SLO (class "error",
  `n_drain_timeouts`) but does not invalidate the probe; any other request error still does.
- **Pilot design (C33).** 4 rates × 3 repeats × 60 s (first 15 s excluded), coarse probes 45 s. It
  is cheaper than the dense design above and is used for the go/no-go only.

## Foreign-load guard (`bench/guard.py`), added after the 2026-11-24 incident

The stage-0 GPU is shared with a Windows host. On 2026-11-24 a game ran during the goodput
searches (see `results/SUSPECT_RUNS.md` and STAGE0.md). On WSL2, NVML lists no processes, so
the guard **infers** foreign load:

- **Desktop calibration before each cell** (owner decision, 2026-11-24). Sample NVML for 60 s
  with no engine of ours running, and record every sample (`guard_calibration.json`). The
  desktop's own memory moves by hundreds of MiB within seconds: 1,908–2,275 MiB on stage 0. A
  fixed 256 MiB limit therefore tripped on desktop noise (`*_guardcheck3-r16`).
  **swing = max − min** of the window; **baseline = the window maximum**; every memory limit is
  **swing + 256 MiB**. Launch is refused if the window maximum is above 2,560 MiB or utilization
  is above 5 %.
- **Engine reference.** Engines allocate 300–400 MiB more after "ready", once they serve
  requests. A footprint taken at ready made the first guard trip on our own engine
  (`*_guardcheck2-r16`). The reference is total used with the engine warmed up and idle, taken
  after the warmup burst. Warmup is checked for idle utilization only.
- **Per probe:** an idle window before and after the probe, and 1 s sampling during it. Idle
  windows wait 1.5 s, then sample 3 s, because NVML utilization is a trailing average. The probe
  is **invalid** if total used rises more than **swing + 256 MiB** above the reference, or if
  idle-window utilization goes above **5 %**.
- **Post-run residual (attribution-free):** after our engine exits, the **minimum** of a 3 s
  window minus the baseline must be ≤ swing + 256 MiB, and utilization ≤ 5 %. Memory a game holds
  persists, so it shows in the minimum; a single compositor spike doesn't. Otherwise **every probe
  of the cell is invalid** (`result.json` `valid: false`, `guard_postrun.json`).
- The reproduction scripts under `scripts/repro/` run the same calibration and post-run check.
- **Host CPU** not attributable to the engine's process group or the load generator is recorded
  every second, from `/proc` plus `/proc/stat` steal time, in `guard.json` and `summary.json`.
  It does not gate validity. A Windows process's CPU use is not visible inside the WSL VM
  except, possibly, as steal.
- **On a trip, the run stops. It is never retried.** The probe is marked invalid with the reason,
  the goodput search is aborted (`goodput.json` status `aborted: foreign-load guard tripped`),
  and `bench.cell` exits with code 3. Heavy GPU runs start only when the owner says the machine
  is free.
- Not yet validated: whether a Windows game's memory and utilization show up in WSL2's NVML
  totals. The owner could check this once by starting a game during a short guarded run.

## Baseline configurations (Task 5, `docs/BASELINES.md`)

`EngineConfig.baseline` selects one of four vLLM configurations; every other field means the same.

| baseline | engine class | processes | adapter handling |
|---|---|---|---|
| `native` (default) | `VLLMEngine` | 1 | `--enable-lora`, runtime registration, `max_loras` slots |
| `base` | `VLLMEngine` | 1 | no LoRA flags; every request's `model` is the base model; registration and the adapter assertion are skipped (replaced by a model-field check) |
| `merged` | `PoolEngine` | k copies (`copies`, default = as many as fit the budget, ≤ catalog size) + proxy | merged checkpoint per adapter (`scripts/make_merged.py`); adapter i on copy i mod k; a copy swaps among its own adapters when it owns more than one |
| `swap` | `PoolEngine` | 1 + proxy | one merged model resident; drain and `reload_weights` on adapter change |

- **The proxy** (`bench/engines/swap_proxy.py`) is the engine process the harness launches. It starts the
  k vLLM copies one after another (ports `port+10+i`, each healthy before the next starts), then serves
  `/v1/completions`, `/health`, `/v1/models`, `/metrics` and `/proxy/stats` on `port`.
- **Scheduling** is FCFS with pull-forward (C29).
- **Model field.** The proxy rewrites the response `model` field to the adapter that was actually
  resident, so the per-request model check still means something.
- **Metrics.** `/metrics` concatenates the copies' series with a `backend` label, reports the max KV
  usage across copies, and adds the proxy queue as `vllm:num_requests_waiting{backend="proxy"}`.
- **Swap statistics.** Every probe records the swaps during it (`summary.json["swaps"]`: count, per
  second, durations, errors). A swap error invalidates the probe.
- **Swap mechanism.** The swap is vLLM's in-place `reload_weights(weights_path=…)` via `POST
  /collective_rpc` (`VLLM_SERVER_DEV_MODE=1`). It exists in 0.29 and 0.34, but not in 0.9, where
  merged/swap would need a process restart.
- **Memory.** All four configurations use the `equal_knob` arm at the same total budget (C30); `PoolEngine`
  refuses any other arm. Without MPS (WSL2) the k copies time-slice the GPU.
- **Cell options** used by the pilot:
  - `high_water: false` registers adapters without the high-water burst (for merged/swap a uniform burst
    over 128 adapters is ~128 swaps; the footprint is capped by the knob anyway).
  - `throughput: {concurrency: [8, 32], duration, warm}` runs closed-loop probes (`bench/loadgen/closed.py`;
    TTFT there is measured from send).
  - `drain_timeout_s` sets the drain timeout.
  - `dense.min_requests` and `dense.coarse.min_rate` (C32).

## Matrix runner (`bench/matrix.py`)

A cell = engine, config overrides, memory arm (`equal_kv` is primary), preparation, and one of
fixed-rate `probes` / coarse `goodput` / `dense`. State lives in an append-only
`matrices/<name>.events.jsonl`: a `cell_done` cell is skipped, and a probe with a valid `probe_done`
is reused, never rerun. The adapter-applied assertion runs at the start and end of every cell, and
the response `model` field of every request is checked. Exit codes: 3 = guard tripped, 4 = adapter
not applied, 0 = done or deadline.

## Stage 1 (`scripts/stage1/`)

`provision.sh` goes from a fresh Ubuntu 24.04 VM with an NVIDIA driver to a passing smoke matrix.
`preflight.py` fails fast on driver, GPU memory, disk, RAM, gcc, env.sh, HF token and model access,
ports and guard baseline. `make_catalogs.sh` builds the r8/16/32/64 and census-mix catalogs.
`make_matrices.py` writes the smoke matrix and the 44-cell rehearsal (C27, C28), and `estimate.py`
gives time and cost before renting.

## Seeds

There is one master seed per run. Every stream (arrivals, adapter sampler, rank
permutation, drift, prompts) gets its own `SeedSequence` child, keyed by a fixed
name. Changing one stream's parameters doesn't change the others.
