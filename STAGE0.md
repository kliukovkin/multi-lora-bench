# Stage 0: end-to-end pipeline on the debug box

**Nothing here is a paper number.** Stage 0 runs on a WSL2 box with an RTX 5080 16 GB shared with a
Windows desktop. It exists to debug the whole pipeline on a small model: load generator, engines,
correctness check, goodput search and result handling. Conventions are in [docs/DESIGN.md](docs/DESIGN.md),
the methodology decisions in [docs/DECISIONS.md](docs/DECISIONS.md), and every number below comes from
a directory under [results/](results/). The tables are produced by `scripts/stage0_tables.py`.

## Setup

| | |
|---|---|
| Host | Windows + WSL2 Ubuntu 24.04, kernel 6.18.58.1-microsoft-standard-WSL2, 24 vCPU, 27 GB RAM |
| GPU | RTX 5080 16 GB (sm_120), Windows driver 621.24; the desktop uses 1.1–2.3 GiB of it |
| vLLM | **0.34.0**, torch 2.14.0+cu132, triton 3.8.0, flashinfer 0.7.3, cuda-toolkit 13.2.1 (nvcc 13.2.78, cudart 13.2.75) |
| SGLang | **0.5.23**, torch 2.14.1+cu132, triton 3.8.0, flashinfer 0.7.2, cuda-toolkit 13.2.2 (nvcc/cudart 13.2.86) |
| Client | `.venv-bench`: torch 2.14.0+cu132, transformers 5.22.2, peft 0.22.0, aiohttp 3.14.5, nvidia-ml-py 13.615.71 |
| Lockfiles | [env/vllm.lock.txt](env/vllm.lock.txt), [env/sglang.lock.txt](env/sglang.lock.txt), [env/bench.lock.txt](env/bench.lock.txt); rebuild with [scripts/setup_envs.sh](scripts/setup_envs.sh) |

**The cell.** Qwen/Qwen3-1.7B, bf16. 128 synthetic adapters, all-linear, rank 16, float32 on disk
(66.5 MiB each). Zipf α ∈ {1.2, 0.8}. Poisson arrivals. 512 input / 128 output tokens, exactly
(token-ID prompts; `max_tokens = min_tokens = 128`, `ignore_eos`; verified against the server's
`usage` on every request). Pinned in both engines: max batch 64, max model length 2048, prefill
chunk 2048, decode CUDA graphs up to batch 64, 16 GPU LoRA slots, 128 CPU LoRA slots, max LoRA
rank 16, prefix caching off. GPU budget **10 GiB measured under load** (see below). SLO: TTFT ≤ 1 s
and TPOT ≤ 50 ms for ≥ 95 % of requests. Goodput search: 90 s probes, bracket [2, 4] req/s doubled
upward, then geometric bisection to 10 %.

## Results

### Goodput (guarded runs, budget calibrated on the loaded peak)

| engine | Zipf α | goodput (req/s) | bracket | KV after calibration | loaded peak | run |
|---|---|---|---|---|---|---|
| vLLM | 1.2 | **13.45** | 13.45–14.67 | 46,080 tok (4.92 GiB) | 9.97 GiB | `20261125T080625Z_vllm_cell2-…zipf1.2…` |
| vLLM | 0.8 | **9.51** | 9.51–10.37 | 46,080 tok (4.92 GiB) | 9.97 GiB | `20261125T082235Z_vllm_cell2-…zipf0.8…` |
| SGLang | 1.2 | **13.45** | 13.45–14.67 | 31,826 tok (3.40 GiB) | 9.76 GiB | `20261125T083856Z_sglang_cell2-…zipf1.2…` |
| SGLang | 0.8 | **10.37** | 10.37–11.31 | 31,410 tok (3.36 GiB) | 9.92 GiB | `20261125T091800Z_sglang_cell3-…zipf0.8…` |

- Every probe of these runs is valid. p99 send lag was at most 3.6 ms against the 5 ms gate. The
  foreign-load guard didn't trip: memory growth ≤ 32 MiB, 0 % GPU utilization in every idle window,
  ≤ 0.63 foreign CPU cores, 0 % steal.
- The earlier run of SGLang at Zipf 0.8 under the same tag (`20261125T085612Z_…cell2…`) gave the same
  goodput, but its calibration **did not converge**: 10.55 GiB loaded, `calibrated=false`. It is kept,
  and superseded by the `cell3` rerun after the calibration fix (DECISIONS.md C13).
- **Skew matters more than the engine here.** Going from Zipf 1.2 to 0.8 costs vLLM 29 % of its
  goodput (13.45 → 9.51) and SGLang 23 % (13.45 → 10.37). At α 0.8 SGLang is one search step ahead
  of vLLM. That's a single 10 % bracket from one search per cell on a debug box, so treat it as a hint.
- **Why the KV gap doesn't show up in goodput (likely, not proven).** At the knee, TPOT p99 is
  18–20 ms on both engines and TTFT rises from queueing; the KV pools are not full. The cell appears
  to be limited by compute and LoRA slots before it is limited by KV capacity.

### Finding: equal memory at startup is not equal memory under load

> **With both engines calibrated to ~10 GiB at ready (the state of all runs before 23:48 PST
> 2026-11-24), SGLang held ~11.7 GiB under load and vLLM ~10.4 GiB: about 1.3 GiB more for SGLang.**
> Calibrated on the loaded peak (owner decision D2), the same 10 GiB gives **vLLM 46,080 KV tokens
> and SGLang 31,410–35,392, so vLLM has about 42 % more KV capacity at equal memory.**

| | vLLM 0.34 | SGLang 0.5.23 |
|---|---|---|
| Memory growth after "ready" under the cell's traffic | +0.43 GiB | **+0.8 to +1.9 GiB** (varies by launch) |
| Footprint under load, calibrated at ready (old runs) | ~10.4 GiB | **~11.7 GiB** |
| KV tokens, calibrated at ready (old runs) | 50,176 | 43,218–43,516 |
| KV tokens, calibrated on the loaded peak (new runs) | 46,080 | 31,410–35,392 |
| What the memory knob covers | `gpu_memory_utilization`: a per-instance cap on all memory | `mem_fraction_static`: weights + KV + LoRA pool, as a fraction of free memory at launch. The CUDA context, graphs and activations (~1.9 GiB) come on top |

- The growth that a pure burst (128 concurrent requests) misses appears within 2–4 s of steady
  open-loop traffic that mixes chunked prefill with decode: SGLang +974 MiB
  (`20261125T074851Z_sglang_guardcheck5-r16`). The high-water step now replays the cell's own
  workload at overload (DECISIONS.md C2).
- SGLang's loaded peak is noisy and non-linear in its knob: 13.90 → 8.73 → 10.38 → 9.92 GiB over
  four relaunches (`20261125T091800Z_…`). That is why calibration now uses a secant step with up to
  4 relaunches. Run to run, SGLang's KV after calibration varies by about ±6 % (31.4k–35.4k tokens).

### Reproducibility of a goodput search on this box

Old runs: before the guard existed, calibrated at ready, 20:17–21:00 PST, not known to be affected
by the game (see the incident section). New runs: guarded, calibrated on the loaded peak, 00:06–01:38 PST.

| engine | α | old goodput | new goodput | Δ | SLO attainment, old → new, at rates both searches probed |
|---|---|---|---|---|---|
| vLLM | 1.2 | 13.45 | 13.45 | 0 | 13.45: 0.986→0.977, 14.67: 0.883→0.857, 16: 0.760→0.701 |
| vLLM | 0.8 | 9.51 | 9.51 | 0 | 9.51: 0.999→0.987, 10.37: 0.932→0.935, 11.31: 0.843→0.853 |
| SGLang | 1.2 | undetermined (2 invalid probes) | 13.45 | — | — |
| SGLang | 0.8 | 10.37 | 10.37 | 0 | 9.51: 0.994→0.998, 10.37: 0.985→0.981, 11.31: 0.906→0.884 |

- **Goodput reproduced to within the search's resolution in all three comparable cells.** The new
  runs had different memory: vLLM −0.43 GiB of KV, SGLang about −1.8 GiB under load. Equal goodput
  values mostly mean both searches visited the same rates and landed in the same 10 % bracket
  (DECISIONS.md C14). Attainment at the same rate moved by ≤ 2.6 points near the knee and by up to
  5.9 points in overload (vLLM, 16 req/s).
- SGLang's 1.2 cell, undetermined in the old run, now gives a goodput. The old run's failure was
  two send-lag-invalid probes at 2 req/s (see the unexplained items below).

### Cost of SGLang deterministic mode

Equal ~10 GiB loaded budget, Zipf 1.2, 512/128, 90 s at a fixed rate, all requests within SLO
(`results/*_sglang_determcost-*`):

| config | rate | KV tokens | TPOT p50 / p99 | TTFT p50 / p99 |
|---|---|---|---|---|
| normal, prefill chunk 2048 (default) | 4 | 34,023 | 7.3 / 9.8 ms | 42 / 207 ms |
| normal, prefill chunk 4096 | 4 | 33,595 | 7.3 / 9.8 ms | 40 / 222 ms |
| `--enable-deterministic-inference`, chunk 4096 | 4 | **19,821** | **8.8 / 11.1 ms** | 44 / 208 ms |
| normal, prefill chunk 2048 | 8 | 32,765 | 9.1 / 13.6 ms | 51 / 268 ms |
| normal, prefill chunk 4096 | 8 | 32,139 | 9.2 / 13.7 ms | 53 / 247 ms |
| `--enable-deterministic-inference`, chunk 4096 | 8 | **21,209** | **10.5 / 15.3 ms** | 56 / 254 ms |

At equal loaded memory, deterministic mode **costs ~38 % of KV capacity and adds 15–20 % to TPOT**;
TTFT is essentially unchanged. The 4096-token prefill chunk it requires (it refuses to start with 2048)
costs nothing measurable on its own. It also forces the PyTorch sampling backend and disables the
radix cache with FlashInfer. Its goodput was not searched. Performance is always measured in normal
mode; deterministic mode is used only as a reference in the correctness check.

### Correctness check (bench/correctness)

Teacher-forced adapter-delta logprobs against HF PEFT in float32, with 8 adapters at ranks 8–128,
mixed batches of 72 requests in flight, and greedy decode rescored by HF (method in DESIGN.md).

| engine | tolerance (3 × floor) | worst correct residual | closest wrong adapter | correct items | decided negatives | underpowered |
|---|---|---|---|---|---|---|
| vLLM | 0.184 | 0.122 | 0.503 | 216/216 pass | 51/51 fail | 17 |
| SGLang | 0.140 | 0.111 | 0.524 | 216/216 pass | 51/51 fail | 17 |
| SGLang deterministic | 0.111 | 0.104 | 0.514 | 216/216 pass | 51/51 fail | 17 |

The alpha×2 scaling bug is caught on every decided pair (residual ≥ 1.27). All 17 underpowered
controls are on the code passage, which the model predicts almost perfectly, so no adapter moves
it. These runs were calibrated at ready (DECISIONS.md C4).

## Engine findings

Each has a minimal reproduction under [scripts/repro/](scripts/repro/). The reproductions run with
the foreign-load guard and write `results/*_repro-*`. Versions are as in the setup table.

### E1. vLLM 0.34: LoRA requests are not run-to-run deterministic

The same isolated scoring request (53 tokens, one all-linear rank-16 adapter), sent 10 times:
**the base model gives 1 distinct result, the adapter gives 10 distinct results**, with a maximum
per-token difference of 0.237 nats. With `VLLM_BATCH_INVARIANT=1`, both give 1 distinct result.
In the correctness check, isolated adapter repeats differ by up to 0.054 nats mean.
Likely cause, from the code: the default LoRA shrink config uses `split_k=64` for batches < 128 and
accumulates with `tl.atomic_add` (`vllm/lora/ops/triton_ops/utils.py`, `kernel_utils.py:356`). Batch-
invariant mode forces `split_k=1`. In SMOKE (q,v rank-16, decode only) vLLM *was* bit-exact, so the
effect depends on the shape and the path.
Repro: `.venv-bench/bin/python scripts/repro/lora_repeat_determinism.py vllm [--env VLLM_BATCH_INVARIANT=1]`
→ `results/20261125T102150Z_vllm_repro-repeat-determinism/`,
`results/20261125T102346Z_vllm_repro-repeat-determinism-VLLM_BATCH_INVARIANT/`.

### E2. SGLang 0.5.23: nondeterminism with LoRA, and the deterministic mode

- SMOKE (Task 1): identical sequential greedy base requests drifted by up to ~0.09 nats and sometimes
  flipped a token; the radix cache was ruled out.
- Tonight, isolated repeats were **bit-exact** in both the correctness check and the minimal
  reproduction: 10/10 identical for base and adapter
  (`results/20261125T102539Z_sglang_repro-repeat-determinism/`).
- In the correctness check's mixed batches, the same base request's logprobs **depend on what
  shares its batch**: up to 0.048 nats mean in normal mode, 0.000 in deterministic mode. vLLM shows
  this too, up to 0.080. The minimal reproduction (`scripts/repro/batch_invariance.py`; a target
  among 15 other requests, rank-16 only) **did not reproduce it on any engine** (0.0 difference). The
  trigger needs more than that script does: the check had 72 requests in flight, 8 distinct adapters,
  and ranks up to 128. Until that's narrowed down, the reproduction is
  `bench.correctness.check --engine sglang` (`prefill_mixed_batch_base` rows).
- The cost of deterministic mode is in the table above. It needs `--chunked-prefill-size 4096` on
  this GPU or it refuses to start (SMOKE.md, Problem 7).

### E3. No tuned LoRA kernel configs on this GPU, in either engine

- **SGLang** ships tuned csgmv configs for **one GPU and one rank only: NVIDIA H200, rank 64**
  (7 files under `sglang/kernels/ops/lora/dense/csgmv_configs/triton_3_5_1/`), keyed to Triton 3.5.1
  while 3.8.0 is installed. Every shape this model needs, at rank 16 and 64, falls back to defaults
  on the RTX 5080. **Even on an H200, the rank-16 center point would run untuned.** The tuning
  script is in the SGLang source repo (`benchmark/kernels/lora_csgmv/`), not in the wheel.
  Repro: `.venv-sglang/bin/python scripts/repro/sglang_lora_tuned_configs.py`
  → `results/20261125T102145Z_sglang_repro-tuned-configs/output.txt`. The server logs say
  `LoRA shrink/expand (K=…, R=16): no tuned config, using defaults`.
- **vLLM** ships no LoRA configs at all. It reads `VLLM_TUNED_CONFIG_FOLDER` and logs
  `Using default LoRA kernel configs`.
- The comparison is therefore symmetric (both untuned), but stage 1 must decide whether to tune both,
  and on which GPUs.

### E4. SGLang serves a bare adapter name with the base model, with no error

`"model": "<adapter>"` (vLLM's convention) returns **exactly the base model's output with HTTP
200**. `"model": "<base>:<adapter>"` routes correctly. inference-perf at `f3c0d50` sends the bare
name (`openai_client.py:687`; `SGlangModelServerClient` does not override it), so its
`lora_traffic_split` against SGLang measures the base model. Our engine abstraction owns the routing.
Repro: `scripts/repro/sglang_bare_adapter_name.py` → `results/20261125T103544Z_sglang_repro-bare-adapter-name/`.

### E5. Other engine behaviour that matters for a harness

- **vLLM's KV capacity depends on free memory at launch.** The default extensible KV cache is sized
  from memory actually free after graph capture, so the same knob gives 48,128 or 50,176 tokens
  depending on the desktop's usage at that moment. KV is read back after every launch.
- **SGLang's SIGINT exit code is 1, or −9** (its own `kill_process_tree(include_parent=True)`).
  Every process does exit and the memory is freed. vLLM exits 0.
- **SGLang CLI:** `--cuda-graph-max-bs` doesn't exist in 0.5.23. argparse rejects it as an ambiguous
  prefix of `--cuda-graph-max-bs-decode` / `-prefill`. Use `--cuda-graph-max-bs-decode`. By default
  SGLang captured decode graphs only up to batch 8 (SMOKE) against vLLM's much larger set, so this
  knob must be pinned.
- **Runtime adapter registration**, all-linear rank-16 float32, 66.5 MiB. In the guarded runs the
  median was 62 ms (vLLM) and 132 ms (SGLang) per adapter, i.e. 8 s vs 19 s for 128 adapters. The
  night's first runs were slower: about 134 ms and 326 ms median.
- SGLang needs an in-repo CUDA toolkit shim, a matched nvcc, and `SGLANG_JIT_CACHE_DIR` set
  explicitly (SMOKE.md, Problems 3–6).

## Incident: foreign GPU load on the shared host (2026-11-24)

- **What happened.** The owner reported a video game running on the same Windows host and GPU. First
  estimate: 1–2 hours. **Corrected: only a couple of minutes, closed at about 21:16 PST.**
  [results/SUSPECT_RUNS.md](results/SUSPECT_RUNS.md) (see its git history) first marked every run
  before 21:20 and now lists only the two runs overlapping 21:10–21:20 PST: the send-lag
  reproductions, which showed no spikes. Nothing was deleted.
- **What the logs could say.** Very little. Before the guard, GPU memory and utilization were sampled
  only between runs (1.5–1.66 GiB, 0 %, at every pre-launch snapshot from 19:58 to 21:13). It is still
  unverified whether WSL2's NVML even sees a Windows game (open item O1).
- **The response: a foreign-load guard** (`bench/guard.py`, DESIGN.md). It runs a 60 s idle desktop
  calibration (limits = desktop swing + 256 MiB), checks a post-warmup memory reference, checks GPU
  utilization only in idle windows, checks the residual after our engine exits, and records foreign
  CPU. A trip invalidates the probe and stops the run, with no retry.
- **The guard's own false positives, each kept as a results directory and fixed:**
  1. `*_guardcheck-r16`: `Monitor` crashed, because a field named `_stop` shadowed `Thread._stop()`.
  2. `*_guardcheck2-r16`: tripped on our own engine. Engines grow 300–400 MiB after "ready", and NVML
     utilization is a trailing average. Fix: take the reference after warmup; wait 1.5 s before each
     idle window.
  3. `*_guardcheck3-r16`: tripped on the desktop's own noise, which moved 1,908–2,275 MiB in seconds,
     above a fixed 256 MiB limit. Fix: owner decision D1, calibrate limits from the desktop's swing.
  4. `*_guardcheck4-r16`, `*_guardcheck5-r16`: tripped on SGLang's own growth under load (+1.43 /
     +0.97 GiB). That led to finding the memory asymmetry above. Fix: owner decision D2 plus the two-phase
     high-water step.
  In every case the post-shutdown residual was ≤ 0 MiB, i.e. the memory was ours. No genuinely
  foreign load was detected after 21:20 PST.

## Unexplained or flaky

- **SGLang send-lag spikes and slow first probes, 20:43–20:50 PST.** In the first probe of each
  SGLang search, 3–5 of 180 requests had 10–61 ms of client send lag (p99 up to 15 ms, so the probe
  was invalid), and server TTFT p99 was 0.5 s against 0.08 s on the retry. **The game is ruled out**
  (corrected timeline: it ran only around 21:14–21:16). Also ruled out, from data:
  - JIT compilation: no new files in any JIT cache during those probes.
  - Adapter first use: the retry with the same seed requested no new adapters and still had spikes.
  - Low request count at a low rate: later low-rate probes had none.
  - Time since engine start: a dedicated 6-minute reproduction 30 s after ready had none
    (`20261125T050520Z_sglang_repro-send-lag-after-start`).

  **It did not recur in any guarded run.** The cause is unknown. Remaining candidates are host-side
  (Windows/WSL scheduling) and can't be checked with the instrumentation those runs had.
- **SGLang's first probe of every search still has a slow TTFT tail.** Even in the clean guarded runs:
  p99 0.33–0.35 s at 2 req/s against 0.12–0.22 s at 4 req/s in the next probe; vLLM 0.09–0.10 s.
  There's no send lag now, so it is server-side and reproducible. Not investigated further; the first
  probe is far below the knee, so goodput isn't affected.
- **SGLang loaded-peak calibration is noisy** (±0.5 GiB between relaunches with similar knobs), so
  KV after calibration varies by ~±6 % between runs, and one run did not converge before the fix.
- **vLLM KV capacity follows free memory at launch** (E5). Overload attainment varies by up to ~6
  points between identical searches (vLLM α 1.2 at 16 req/s: 0.760 vs 0.701).

## Harness bugs found and fixed tonight

The seed-flag collision in the CLI; a wrong SGLang CUDA-graph flag; SGLang memory semantics misread
(the fixed `B/free` mapping overshot by 1.95 GiB); the absolute-logprob correctness statistic let
weak adapters through (now the delta statistic plus a power check); `--from-run` relative paths;
the guard bugs listed above; calibration not converging (now a secant step); a repro batch script
that would not have stopped on a guard trip (stopped and rerun). Each is in git history and, where it
produced runs, under `results/`.

## Open items

- **O1. Is a Windows game visible from WSL2?** Does NVML's total used / utilization inside WSL2 include
  a Windows game? Needs the owner at the keyboard: start a game during a short guarded run and check
  that the guard trips. Until then the guard is validated only against the desktop and our own engines.
- **O2. Upstream reports (owner's call: accounts, CLA, publishing).** inference-perf: the bare SGLang
  adapter name and the unseeded `ConstantLoadTimer`. SGLang: the DeepGEMM SM120 probe not catching
  `AssertionError`, and the missing tuned LoRA configs at rank ≠ 64 and on GPUs other than the H200.
  vLLM: LoRA split-K nondeterminism.
- **O3.** Narrow down the trigger for batch-dependent logprobs (E2) and turn it into a minimal
  reproduction.
  2026-12-18 (branch `upstream-68107`, `scripts/repro/o3_compare.py`): on vLLM 0.34.0 **not** the `lm_head`
  LoRA wrapping of vllm#68107. With the seven projections as `--lora-target-modules` the 8 mixed-batch base rows are
  bit-identical to the default run and to 2026-11-25 (max 0.0799, mean 0.0385 nats); `VLLM_BATCH_INVARIANT=1`
  gives 0. It is plain batch non-invariance of the base path in mixed prefill batches.
- **O4.** Decide for stage 1 whether to tune the LoRA kernels of both engines (E3).
- **O5.** Not yet exercised end-to-end: Gamma CV 2/4 arrivals, the drift sampler, and mixed-rank catalogs
  (all unit-tested only), plus goodput in SGLang deterministic mode.
- **O6.** One search per cell. Repeated searches, with confidence intervals, belong in stage 1.
