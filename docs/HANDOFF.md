# Handoff: multi-lora-bench (state at 2026-11-27 07:10 PST, Task 6: pilot 2 done, GO on a narrowed claim)

Read this first, then docs/DESIGN.md (how things are measured) and docs/DECISIONS.md (why).
STAGE0.md, STAGE0B.md, PILOT.md and PILOT2.md hold the results so far. **Stage-0 numbers never go into the paper.**

## Direction (changed 2026-11-25, Task 5)

The paper now measures **what "vLLM" means as a multi-LoRA baseline**. The companion literature study
found five configurations under that name (native multi-adapter 17 papers, merged weights 6, bare base
model 3, paired with a separate fine-tuning framework 3, custom model swap 1), and only 11 of 40 papers
state a version. The paper measures how much the choice changes results on identical workloads,
re-baselines 2–3 published headline speedups where the code can be run, and ships the workload package
and adapter census.

- The slot sweep replicates and extends CLIMB (ICML 2026, "LoRA residency cliff") and cites it.
- The vLLM /metrics growth is a cited caveat.
- Leaderboard, LMDeploy and TensorRT-LLM are dropped; SGLang is one reference point.
- First step: a go/no-go pilot on this box. Read `docs/BASELINES.md` and PILOT.md.

## Standing rules from the owner

- **GPU window: every night 22:00–08:00 PST** heavy GPU runs are allowed without asking (the owner can move
  a single night's window: 2026-11-26 it was 00:00–08:00; follow the latest owner message). **No engine
  launches outside it** (stop by ~07:45). Outside the window, only when the owner says the machine is
  free. It is the owner's Windows PC (WSL2, RTX 5080 16 GB). If the foreign-load guard detects
  *genuinely* foreign load during a run: stop and report, never retry.
- Methodology and harness decisions: take your recommended option, log it in docs/DECISIONS.md
  with the rejected alternatives, and continue. Stop and wait only for money, accounts, publishing or
  contacting anyone outside, whether the machine is free, deleting data, or genuinely foreign load.
- **Nothing under `results/` is ever deleted or overwritten.** Every run gets a new
  `results/<UTC ts>_<engine>_<tag>/`. Raw logs are kept and results are committed.
- Commit in small steps and push. Git author: `-c user.name=kliukovkin -c user.email=<owner's email>`.
  Commit messages end with the Co-Authored-By / Claude-Session trailer lines.
- Draft upstream issues in `docs/upstream/` only. Filing them is the owner's decision.
- **Harness thresholds are ours to decide without asking** (owner, 2026-11-26); log them in DECISIONS.md.
- **Never interrupt the decision-relevant matrix for a side run** (owner, 2026-11-26): side checks such as
  old-release smoke tests are queued after it, time permitting.

## Repo map

```
env.sh                 source first: every cache goes into ./.cache (HF, uv, triton, sglang JIT, ...)
scripts/setup_envs.sh  builds .venv-vllm (vLLM 0.34.0), .venv-sglang (SGLang 0.5.23), .venv-bench (client)
scripts/make_synthetic_adapters.py   PEFT adapters: --rank 8..128 | --rank-mix census, float32 default
bench/loadgen/         arrivals (Gamma/Poisson), sampler (uniform/zipf/drift), prompts, runner (client),
                       sharded (multi-process client), nullserver (CPU stub engine)
bench/engines/         base (Engine, EngineConfig, calibration), vllm, sglang, metrics (/metrics scraper,
                       separate process), checks (adapter-applied assertion), kvbytes, calib_cache,
                       pool + swap_proxy (merged / swap baselines, Task 5)
bench/guard.py         foreign-load guard (NVML + /proc)
bench/cell.py          single cell CLI (load | goodput); older, still works
bench/matrix.py        YAML matrix runner with checkpoint/resume  <- use this
bench/goodput.py       coarse search + dense design;  bench/stats.py  isotonic / crossing / bootstrap
bench/correctness/     check.py (teacher-forced adapter-delta check vs HF PEFT fp32)
scripts/repro/         minimal engine-behaviour reproductions
scripts/make_merged.py merged checkpoints per adapter (CPU) for the merged / swap baselines
scripts/analysis/      stage0b_report.py, dense_report.py, firstprobe_table.py, adapter_strength.py, client_capacity.py,
                       pilot_report.py
scripts/stage1/        provision.sh, preflight.py, estimate.py (stage-1 rehearsal kit)
matrices/              *.yaml cell lists + *.events.jsonl checkpoint logs (append-only)
results/               immutable run outputs; results/SUSPECT_RUNS.md
tests/                 pytest, no GPU: `.venv-bench/bin/python -m pytest`
```

## How to run each kind of cell

Always run `source env.sh` first. Every command below is a GPU run, so on the stage-0 box only inside the
22:00–08:00 PST window (or with the owner's go-ahead).

- **Matrix (preferred):** `.venv-bench/bin/python -m bench.matrix matrices/<name>.yaml --deadline HH:MM`.
  A cell has `id`, `engine`, optional `engine_config` (`memory_arm`, `kv_tokens`, `max_loras`, …),
  `extra_env`, `prep` (`touch_all_adapters`, `batch_sweep_warmup`), `cold_probe`, and one of
  - `probes:` a list of fixed-rate probes (`id`, `rate`, `duration`, `sampler`, `catalog_limit`, `base_fraction`)
  - `goodput:` coarse search (`lo`, `hi`, `duration`, `rel_precision`, `max_probes`)
  - `dense:` coarse bracket, then 5 rates × 3 repeats × 300 s
  Resume by running the same command again: finished cells are skipped and valid probes are reused.
  Exit codes: 3 = guard tripped, 4 = adapter not applied, 0 = done or deadline.
- **Correctness:** `.venv-bench/bin/python -m bench.correctness.check --engine vllm|sglang [--deterministic]
  [--env VLLM_BATCH_INVARIANT=1] --tag X`. Re-analysis without an engine: `--from-run results/<dir>`.
- **Reproductions:** `.venv-bench/bin/python scripts/repro/<name>.py <engine>`.
- **Reports (CPU):** `scripts/analysis/stage0b_report.py <matrix>`,
  `dense_report.py matrices/<m>.events.jsonl <cell> [--include-first-chunk]`.
- **Client capacity (CPU only, allowed any time):** `scripts/analysis/client_capacity.py`. Measured on this
  box: 1 shard 253 req/s, 2 → 450, 4 → 1,012, 8 → 1,012 inside the 5 ms gate
  (`results/20261125T160936Z_null_client-capacity`, `…T161116Z…`).

## Decision log, one paragraph each (full text in docs/DECISIONS.md)

- **D1 (owner):** guard memory limits = the desktop's own 60 s swing + 256 MiB; baseline = window max.
- **D2 (owner):** equal memory means equal *under load*: calibrate on the loaded peak after a
  high-water step. Superseded as the *primary* arm by equal KV (Task 3 item 5), still available as `equal_loaded`.
- **C1:** our own load generator rather than extending inference-perf: about 150 of its 45k lines would survive.
- **C2:** high-water = a burst of 2 × max batch, then the cell's own workload at 32 req/s for 12 s.
  A burst alone missed SGLang's mixed-step allocation (+974 MiB).
- **C3:** the post-run guard check uses the window minimum (memory a game holds persists; spikes don't).
- **C4:** correctness and reproduction scripts calibrate at ready (they aren't performance runs).
- **C5:** correctness compares the adapter delta lp(a) − lp(base), which cancels the base-model bf16 error.
- **C6:** tolerance = 3 × the per-engine floor (repeat noise, base-model error; plus adversarial noise since Task 3).
- **C7:** underpowered negative controls are excluded, never counted as passes.
- **C8:** pinned beyond the task: decode CUDA graphs ≤ max batch, prefill chunk 2048, GPU slots 16, host slots 128.
- **C9:** client: TTFT from the first chunk with `choices`; dispatcher sleeps then spins; single asyncio process
  (now also sharded, see DESIGN). The GC part was replaced by C25.
- **C10:** prompts = random IDs from the ordinary vocabulary, exact length, distinct per request.
- **C11:** coarse search: doubling + geometric bisection to 10 %; an invalid probe is retried once; a guard trip aborts.
- **C12:** synthetic adapter b_std = 0.02 × √(16/r), giving a rank-independent update (9.1–9.4 % relative perturbation).
- **C13:** budget calibration uses a secant step with the slope clamped to [0.5, 3], up to 4 relaunches.
- **C14:** reproducibility is reported at the search's own resolution, never as "exact".
- **C15:** adapters not rescaled (already at the 5–10 % perturbation target); pairs without power excluded.
- **C16:** correctness primary criterion = separation (closest wrong / worst correct) ≥ 2, plus identity.
- **C17:** stationarity over 10 s windows; a non-stationary probe counts as a *fail* in searches, not as invalid.
- **C18:** scheduler design knobs (SGLang mixed-chunk) stay at the engine default; recorded.
- **C19:** equal_kv target = 30,720 tokens for Qwen3-1.7B on stage 0.
- **C20:** binding-constraint probes at a fixed 13 req/s, 60 s, plus a slot sweep 4–64.
- **C21:** stationarity also compares against the first 10 s window (an early-saturation blind spot).
- **C22 (now the default):** touch every catalog adapter before the first scored probe. The untouched
  first probe is reported separately as the **cold-catalog** number.
- **C23:** up to 1 % of requests with a multi-token first chunk is tolerated (vLLM coalesces 0.2–2 %).
  Borderline near the knee; report the sensitivity.
- **C24/C25:** long-probe send-lag failures. GC kept enabled with `gc.freeze()`. **This did not fix
  them**: the real cause was C26.
- **C26:** the `/metrics` scraper runs in a separate process and parses only the series it uses.

## Known traps (each one bit us)

- **SGLang adapter routing:** `"model": "<adapter>"` is silently served by the **base model** with HTTP 200.
  Use `"<base>:<adapter>"`. The engine abstraction owns this (`Engine.model_field`), and the adapter-applied
  assertion catches it. Draft issue: `docs/upstream/`.
- **vLLM `/metrics` growth:** `vllm:lora_requests_info` has one series per adapter set ever seen. It
  reached 2.8 MB / 9,862 series in 30 min. Never parse it in the load-generator process (C26).
- **vLLM `--max-cpu-loras` defaults to `--max-loras`**, which sends misses to disk with large catalogs.
  Always set it to at least the catalog size.
- **First-chunk rule (C23):** vLLM sometimes puts 2 tokens in the first chunk; near the knee this is ~1–2 %.
- **Stationarity (C17/C21):** a probe that saturates instantly looks flat; the first-window rule catches it.
- **Short probes overstate goodput** by ~1.5–2 % (90 s vs 300 s with 60 s excluded). Use the dense design.
- **SGLang memory:** `mem_fraction_static` excludes the CUDA context, graphs and activations (~1.9 GiB), and
  SGLang grows 0.8–1.9 GiB after "ready" under load. For equal KV it needs ~1.07 GiB more than vLLM.
- **vLLM extensible KV** is sized from free memory at launch, so it varies run to run unless pinned
  (`--kv-cache-memory-bytes`).
- **SGLang first-probe tail** = first use of each adapter (C22 now touches every adapter first).
- **SGLang CLI:** `--cuda-graph-max-bs` is ambiguous in 0.5.23; use `--cuda-graph-max-bs-decode`.
  Deterministic mode needs `--chunked-prefill-size 4096`.
- **SGLang JIT** needs a CUDA toolkit: built from the pip wheels as `.cache/cuda-home-.venv-sglang`
  (`bench/engines/sglang.py:make_cuda_home`), with nvcc pinned to torch's CUDA (`cuda-toolkit[nvcc]==13.2.x`).
  It also needs `SGLANG_CACHE_DIR` and `SGLANG_JIT_CACHE_DIR`, or caches leak into `~/.cache`.
- **SGLang SIGINT exit code** is 1 or −9 (its own `kill_process_tree`). Not an error.
- **Guard thresholds:** 60 s desktop calibration; limit = swing + 256 MiB; idle windows wait 1.5 s
  (NVML utilization is a trailing average); reference after warmup + high water; post-run uses the window min.
- **WSL2:** NVML lists no processes, so foreign memory is inferred. Steal time reads 0. The desktop's GPU
  memory moves 1.1–2.3 GiB. It is unverified whether a Windows game is visible to NVML at all (open item O1).
  No `python3.12-dev`: use uv-managed CPython (in-repo).
- **`pgrep -f <pattern>` matches your own shell command line.** Anchor the pattern
  (`^\.venv-bench/bin/python -u -m bench.matrix`) or the kill hits your shell.
- **Swap memory is ours:** every `reload_weights` stages ~666 MiB per copy, and all copies can reload at
  once. The guard allowance is copies × the warmup-measured transient (C38), for closed-loop probes too.
- **aiohttp ≥ 3.9 does not cancel a handler when the client disconnects.** The swap proxy needs
  `handler_cancellation=True`, or it keeps swapping for abandoned requests (C40).
- **WSL2 page-cache churn stalls the whole VM** when merged checkpoints (3.4 GB each) exceed the 21 GB page
  cache: the load client stalls too (up to 810 ms). Late sends are flagged, not invalidating, for merged/swap (C38).
- **WSL2 wall clock can step backwards**: rates and durations must use `time.monotonic()`.
- **Closed-loop throughput cannot measure configurations whose latency exceeds the 50 s window** (swap reads
  0.00); report completions over wall time beside it.
- **vLLM 0.29.0 venv**: resolving `cuda-toolkit` and `nvidia-cuda-nvcc` separately gave mismatched CUDA
  versions (13.2 vs 13.5). Pin the whole CUDA wheel set to torch's CUDA.
- **Results git provenance:** `git.json` records the commit at cell start, not at process start (open item).

## Finished

- Task 1 (SMOKE.md): environments, smoke test.
- Task 2 (STAGE0.md, DESIGN.md): load generator, engines, correctness, goodput, guard, incident.
- Task 3 (STAGE0B.md): matrix runner, instrumentation, memory arms, binding constraint, correctness v2,
  the vLLM dense goodput (13.21 req/s [13.01, 13.55]), the SGLang first-probe cause.

## Finished (Task 5)

- PILOT.md: **GO**. Bare base vs native is 1.18× at 1 adapter, 1.28–1.44× at 20 and 2.04–2.73× at 128
  (goodput), with no reloads involved. Merged with one copy equals the bare base, 1.18× native. Merged with
  2 copies over 20+ adapters and model swap are 35–200× below native.
- Old releases on this box: only 0.34.0 runs (0.29.0 and 0.9.0.1 fail at startup; reasons in PILOT.md and
  docs/BASELINES.md).

## Finished (Task 6)

- PILOT2.md: **GO on a narrowed claim**. Bare base ÷ native-best is 1.54–1.93× at 128 adapters, 1.28–1.44×
  at 20 and 1.13–1.23× at 1. native-best ÷ native-default (max_loras only) is 1.21× / 1.41× at 128 adapters
  and 1.00× at 20. Adapter-serving configurations with no reloads stay below 1.3×: merged ÷ native at n = 1 is
  1.13–1.20× per round, and merged on 2 copies reaches ≤ 0.79× of native-n2.
- vLLM 0.29.0 runs on this box (within 2–5 % of 0.34.0). SGLang dense cell: 14.05 [13.79–14.22] vs vLLM 13.21.
- Guard rules C43 (owner standing rule: memory-only trips retry, utilization trips pause and auto-resume), C44
  (send-lag-only fails, cell reopen), C45, C46.

## Half done

- (done 2026-11-27, PILOT2.md group F) **SGLang dense cell** (`matrices/stage0b-dense.yaml`, cell `sglang-dense-z1.2`): was 4 of 15 dense probes
  plus the coarse bracket. Goodput ≥ 13.27 req/s (lower bound). **Resume (GPU, needs go-ahead):**
  `source env.sh && .venv-bench/bin/python -m bench.matrix matrices/stage0b-dense.yaml --deadline HH:MM`.
  The vLLM cell is `cell_done` and gets skipped; SGLang reuses its 4 valid dense probes and 6 coarse probes
  (~60 min left). Note that C22 (touch-all) is now the default. The resumed probes will run with touched
  adapters, while the 4 existing ones were not. Either record that, or rerun the whole cell under a new matrix name.

## Task 5 state

- **Baselines in the engine layer:** `EngineConfig.baseline` = native | base | merged | swap
  (`bench/engines/vllm.py`, `pool.py`, `swap_proxy.py`).
- **Merged checkpoints:** `adapters/qwen3-1.7b-r16-all-128/merged/`, 128 adapters + `__base__`, 361 GB,
  git-ignored. Rebuild with `scripts/make_merged.py` (CPU, ~1 h with 4 workers).
- **Pilot (ran 2026-11-26, see PILOT.md):** `source env.sh && .venv-bench/bin/python -m bench.matrix matrices/pilot.yaml --deadline 07:45`,
  report with `.venv-bench/bin/python scripts/analysis/pilot_report.py`. **Release smoke test:**
  `matrices/versions-smoke.yaml` (0.34.0, 0.29.0, 0.9.0.1; the 0.9.0.1-triton cell only if the
  default one fails: `--only v0.9.0.1-triton`).
- **Pinned venvs:** `.venv-vllm-0.9.0.1` (3.11, torch 2.7.0+cu128) and `.venv-vllm-0.29.0`.
  `.venv-vllm-0.4.0.post1`, `-0.6.3.post1` and `-0.8.5.post1` exist only for the static arch inspection;
  they cannot run on sm_120.

## Task 6 state (night 2026-11-26/27)

- Matrices: `matrices/pilot2.yaml` (A native-best max_loras sweep, B n = 1 interleaved rounds, C merged-n2 on
  2 copies vs native-n2, D native-n20-z1.2 re-centred at 19.5), `matrices/pilot2-v029.yaml` (E, vLLM 0.29.0).
  Chain: `scripts/run_pilot2_night.sh` (idle wait, deadline 07:45). Report: `scripts/analysis/pilot2_report.py`
  -> PILOT2.md. Design: DECISIONS C41; 0.29.0 toolchain fix: C42.
- PILOT.md now has the pairwise table restricted to adapter-serving configurations.
- Ran 2026-11-26 15:09 → 2026-11-27 07:02 (owner pauses 15:31–19:10, 21:39–23:53). All cells done. Logs:
  `logs/pilot2_night.1531-trip.log`, `logs/pilot2_night.1901-2139.log`, `logs/pilot2_night.log`.
- The chain now pauses and resumes by itself on persistent utilization trips (`WINDOW_START_H` sets the
  window start). pilot2.yaml is run 3 times; later passes skip done cells and reopen undetermined ones (C44).

## Open items

- **Pilot cells not completed** (see PILOT.md "Not completed"): rerun them with the same command; finished
  cells are skipped. merged-n20-z0.8 failed on a CUDA "unknown error" inside a reload; whether that recurs is open.
- vLLM 0.29.0 runs since 2026-11-27 (C42). 0.9.0.1 is not fixable without changing the release (Triton).
- **Night-to-night drift** of up to ~8 % (PILOT2.md caveats; cause unknown). Interleave compared configurations
  within a round and compare within rounds.
- v029-native-n1 is a lower bound (grid too low); native-n1 night 2 pooled is a below-grid bound (rounds 1 and 6 slow).
- **Closed-loop throughput for slow configurations:** a longer window, or completions over wall time as the
  official metric for cells whose latency exceeds the window.
- Native vs bare base at n = 20, Zipf 1.2: pinned by the re-centred cell (18.58 [18.56–18.63], PILOT2.md).
- **Stray caches outside the repo** (left in place, not deleted): `~/.nv` (436 MB CUDA JIT cache from earlier
  runs) and `~/.cache/uv` (2 MB). New compile caches go to `./.cache`.

- Stage-1 rehearsal: 44 cells, ~73.5 GPU-h on one L40S (`scripts/stage1/estimate.py`); full design ~800 h.
  The price per hour and the decision to rent belong to the owner. Llama-3.1-8B needs an HF account with the license accepted.

- O1: is a Windows game visible from WSL2's NVML? Needs the owner at the keyboard.
- Upstream issue drafts are in `docs/upstream/`; filing is the owner's decision.
- Test SGLang `--enable-mixed-chunk` as an explanation for its 2× longer decode stalls (STAGE0B).
- `git.json` should record the commit at process start.
- Stage 1: rented L40S rehearsal (scripts/stage1/, matrices/stage1-rehearsal.yaml), then H100s. The
  C27 design predates the direction change; it must be re-cut around the baseline axis after the pilot.
- Re-baselining published speedups needs releases before 0.9, which need an A100 or L40S
  (docs/BASELINES.md). Which 2–3 papers to re-baseline is open.
- The merged configuration without MPS (WSL2) time-slices the GPU. Stage 1 should measure it with and
  without MPS.
