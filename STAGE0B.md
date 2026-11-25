# Stage 0b: reviewer follow-ups (Task 3)

**Nothing here is a paper number** (debug box: RTX 5080 16 GB under WSL2, shared with a Windows desktop).
This file answers the two stage-0 reviews. The harness changes are in docs/DESIGN.md, and every
methodology choice made tonight is in docs/DECISIONS.md (C15–C21, owner to review). Tables come from
`scripts/analysis/stage0b_report.py` and the `verdict.json` files. GPU work ran 02:54–07:44 PST on
2026-11-25 and stopped at the deadline. The foreign-load guard did not trip in any run.

Unless stated otherwise, cells use: Qwen/Qwen3-1.7B, 128 all-linear rank-16 float32 adapters,
512 in / 128 out tokens, Poisson arrivals, max batch 64, prefill chunk 2048, decode CUDA graphs ≤ 64,
SLO TTFT ≤ 1 s and TPOT ≤ 50 ms, both **measured from the scheduled send time**.

## Headline answers

1. **What binds is GPU adapter slots, not KV capacity and not TPOT.** At 13 req/s and equal KV,
   uniform traffic over 128 adapters collapses on both engines (vLLM 21 %, SGLang 19 % attainment;
   **every failure is TTFT**) while KV peaks at only 53–57 %. Uniform traffic over 16 adapters, all
   of which fit in the 16 slots, passes at 100 %. A slot sweep on the cell (Zipf 1.2 over 128) gives
   4 → 8 → 16 → 32 slots = 24 / 48 / 99 / 100 % (vLLM) and 17 / 44 / 99 / 100 % (SGLang). TPOT never
   fails. KV only starts to approach full at 32–64 slots (vLLM peak 95–98 %).
2. **At equal KV capacity the two engines are close on this cell.** In 60 s probes at 13 req/s they
   can't be told apart (99.1 % vs 99.3 %, same failure term, same tail penalty). In 300 s probes near
   the knee SGLang is ~2 points higher (12.88 req/s: 0.987 vs 0.967 over 3 repeats each), and its
   goodput is ≥ 13.27 req/s against vLLM's 13.21. The memory definition (three arms) moves
   attainment by at most 1.7 points.
3. **Correctness passes on all four arms with separation 4.4–5.9×.** The reviewers' "0.237 vs 0.184"
   compared a per-token maximum with a per-item mean. Measured properly, the per-token deviation under
   adversarial batches is up to 1.67 (vLLM) and 1.89 (SGLang) nats, while the per-item mean deviation is
   ≤ 0.11. The 0.237 case would pass.
4. **Goodput (dense design, vLLM): 13.21 req/s, 95 % CI [13.01, 13.55]**, against 13.45 from the coarse
   search. 90 s probes overstate goodput by about 1.5–2 % because the queue keeps growing past 90 s.
   The attainment sd between repeats is 0.5–1.6 points at fixed rates below the knee, so 3 repeats × 5
   rates resolve goodput to about ±1.5 %. SGLang's dense run was cut short by the deadline (item 6).
5. **SGLang's first-probe TTFT tail is first use of each adapter, not low rate.** It follows probe
   position, almost disappears when every adapter is touched once beforehand, and is absent on vLLM (item 8).
6. **Two harness bugs that would have corrupted paper numbers were found and fixed tonight.**
   - vLLM's `/metrics` label-cardinality blow-up (2.8 MB per scrape) made the in-process scraper stall
     the load generator for ~27 ms every second.
   - The stationarity rule had a blind spot for probes that saturate within seconds.
   Both are fixed, with tests (C21, C26).

## Item 1. Matrix runner

`bench/matrix.py <yaml> --deadline HH:MM` runs a list of cells. A cell is engine + config + memory arm
+ preparation + probes / coarse goodput / dense goodput.
- **Checkpoint and resume.** An append-only event log `matrices/<name>.events.jsonl`. A cell with
  `cell_done` is skipped. A probe with a valid `probe_done` is never rerun: its summary is reused from
  the earlier directory (`reused_from`). Tonight's matrices: `matrices/stage0b-{binding,firstprobe,dense}.yaml`.
- **Adapter-applied assertion on every run** (`bench/engines/checks.py`), after registration and before
  shutdown, on 3 adapters (first, middle and last in the catalog) plus the base model:
  - The completion response's `model` field must equal what the engine should return
    (vLLM: `<adapter>`; SGLang: `<base>:<adapter>`).
  - A teacher-forced logprob probe on a prose passage must move each adapter by > 0.02 nats from the
    base, and from the other adapters. Tonight: 0.48–0.83 nats on every cell.
  - **The `model` field of every streamed response in every probe is checked too**; a mismatch
    invalidates the probe. 0 mismatches in every probe tonight.
  - The bare-name SGLang fallback (STAGE0 E4) would fail the logprob probe.
- A guard trip stops the matrix (exit 3), an adapter assertion failure stops it (exit 4), and the
  deadline ends it cleanly before a step that wouldn't finish.

## Item 2. Instrumentation per probe

`bench/loadgen/runner.py` and `bench/engines/metrics.py`. All fields are in each probe's `summary.json`,
`requests.jsonl` and `engine_metrics.json`.

| reviewer request | implementation | stage-0b observation |
|---|---|---|
| which SLO term failed | `slo_fail` per request: `ttft` / `tpot` / `both` / `error` / `length`; counts in `slo_fail_terms` | every failure tonight was TTFT; 0 TPOT failures in any probe |
| latency from the scheduled send time | `ttft_s` and `e2e_s` are measured from the scheduled time; `ttft_from_send_s` kept | in every valid probe p99 send lag ≤ 1.6 ms, so the two agree within ~1–2 ms; 4 dense probes before the C26 scraper fix had p99 7–16 ms and were rejected |
| p99 and max inter-token gap | per request, from chunk arrival times; probe-level distributions | cell at 13 req/s, p99 over requests of each request's largest gap: **vLLM 0.118 s, SGLang 0.256 s** (single worst 0.527 s). Base model only: 0.044 vs 0.125 s. See the finding below |
| TTFT is the first token | `continuous_usage_stats` on every chunk; invalid if any first content chunk reports ≠ 1 completion token; `n_chunks_equal_L` | **every request on both engines: first chunk = 1 token and exactly 128 chunks for 128 tokens** |
| engine metrics during the probe | 1 s scrape of `/metrics`: KV usage, running, waiting, preemptions, LoRA running set | vLLM: `kv_cache_usage_perc`, `num_requests_{running,waiting}`, `num_preemptions_total`, `lora_requests_info`; SGLang: `token_usage`, `num_running_reqs`, `num_queue_reqs`. **0 preemptions in every probe** |
| adapter loads / evictions | simulated LRU slot misses over the arrival sequence (same slot count); vLLM running-set entries as context (they count batch membership changes, not GPU loads) | SGLang exposes no per-load metric; neither engine logs slot loads at INFO |
| stationarity, 10 s windows | non-stationary if TTFT p50 or the engine waiting queue trends up (C17, C21); counts as a fail in goodput searches | flags every collapsed probe (uniform-128, 4 slots, vLLM 8 slots) |
| attainment by popularity | head = top ranks with 50 % of traffic, tail = beyond 90 %, middle in between | cell at 16 slots: head 1.00, middle 0.98, tail 0.97–0.99; at 4 slots the tail drops to 0.01–0.03 |

**Instrumentation bug found and fixed tonight (C21).** The first stationarity rule compared the last
third of windows with the first third. It missed a probe that saturates within ~2 s (SGLang
uniform-128: TTFT windows 1.92 → 3.24 … 3.11 s). It now also compares against the first window. Every
stage-0b table uses the new rule, applied post hoc. The binding matrix ran with the old rule in
memory: that process was started at commit `824c316`, although later cells' `git.json` records a
newer commit.

## Item 3. Adapter cache semantics and equalized knobs

The table of what "16 slots" means and every knob default is in docs/DESIGN.md ("Adapter cache semantics
and equalized knobs"). In short:
- **GPU slots.** vLLM `--max-loras` = SGLang `--max-loras-per-batch` = 16. This is the maximum number of
  distinct adapters per batch, preallocated at max rank, LRU.
- **Host slots.** vLLM `--max-cpu-loras` **defaults to `max_loras`**, which would send most misses to
  disk with a 128-adapter catalog. SGLang `--max-loaded-loras` is unset by default (no cap). Ours:
  **128 in both, which equals the catalog**. This was already set in every stage-0 run, confirmed from
  the recorded launch commands, so stage-0 misses never went to disk.
- **Equalized:** max running requests 64 (defaults: vLLM 128, SGLang derived from KV); prefill tokens per
  step 2048 (vLLM 2048, SGLang 2048 + `max_prefill_tokens` 16384); decode CUDA graphs ≤ 64 (vLLM cap
  512, SGLang [1, 2, 4, 8]); FCFS in both (default in both); prefix caching off.
- **Not equalized (C18):** SGLang `--enable-mixed-chunk` off (vLLM always mixes); SGLang's prefill CUDA graph.

## Item 5. Memory normalization: three arms

At 13 req/s on the cell (Zipf 1.2 over 128, 16 slots):

| arm | engine | knob(s) | KV tokens | loaded peak | ready | attainment | KV usage max |
|---|---|---|---|---|---|---|---|
| **equal_kv (primary)** | vLLM | `kv_cache_memory_bytes` = 30,720 tok | **30,720** | 8.28 GiB | 7.95 GiB | 0.991 | 0.77 |
| **equal_kv (primary)** | SGLang | `max_total_tokens` = 30,720 | **30,720** | 9.35 GiB | 8.62 GiB | 0.993 | 0.78 |
| equal_knob (fraction 0.628) | vLLM | `gpu_memory_utilization` 0.628 | 50,176 | 10.41 GiB | 9.97 GiB | 0.991 | 0.50 |
| equal_knob (fraction 0.628) | SGLang | `mem_fraction_static` 0.628 | 49,888 | 11.72 GiB | 10.68 GiB | 0.976 | 0.51 |
| equal_loaded (10 GiB) | vLLM | utilization 0.603 (2 launches) | 46,592 | 10.03 GiB | 9.59 GiB | 0.986 | 0.54 |
| equal_loaded (10 GiB) | SGLang | fraction 0.509 (2 launches) | 34,002 | 10.15 GiB | 8.94 GiB | 0.991 | 0.71 |

- **At equal KV capacity SGLang needs ~1.07 GiB more GPU memory than vLLM** (9.35 vs 8.28 GiB loaded).
  Equivalently, at an equal loaded footprint vLLM gets ~37 % more KV (46.6k vs 34.0k tokens; stage 0
  measured 42 % on another launch).
- **KV is not binding on this cell at 16 slots.** In every arm KV usage peaks at 50–78 %, and
  attainment moves by ≤ 1.7 points between arms (a single 60 s probe each; see the spread caveat under
  item 6). KV approaches full only once slot churn is removed (32–64 slots: 85–98 %).
- equal_kv does not cap memory. With 64 slots the bigger LoRA pool takes both engines to 10.7–10.9 GiB
  loaded. Footprints are recorded per cell.

## Item 7. The binding constraint

Fixed 13 req/s, 60 s per probe, equal_kv 30,720 tokens. Simulated LRU misses use the same slot count.

| configuration | vLLM att | SGLang att | failing term | TTFT p99 (vLLM / SGLang) | TPOT p99 | KV max | LRU misses/s | max waiting |
|---|---|---|---|---|---|---|---|---|
| base model only | 1.000 | 1.000 | — | 0.08 / 0.07 s | 10.5 / 13.1 ms | 0.58 / 0.74 | 0 | 0 / 0 |
| single adapter | 1.000 | 1.000 | — | 0.10 / 0.08 s | 13.3 / 14.6 ms | 0.78 / 0.76 | 0.02 | 0 / 0 |
| uniform over 16 (fits in slots) | 1.000 | 1.000 | — | 0.11 / 0.13 s | 17.1 / 17.2 ms | 0.88 / 0.75 | 0.3 | 0 / 0 |
| **uniform over 128** | **0.214** | **0.192** | **TTFT (599 / 616)** | 5.77 / 4.90 s | 16.3 / 16.9 ms | 0.57 / 0.53 | **11.1** | 58 / 49 |
| cell: Zipf 1.2 over 128, 16 slots | 0.991 | 0.993 | TTFT (7 / 5) | 1.00 / 0.84 s | 18.1 / 17.4 ms | 0.77 / 0.78 | 4.9 | 8 / 6 |
| cell, 4 slots | 0.235 | 0.171 | TTFT | 17.1 / 15.7 s | 17.4 / 16.6 ms | 1.00 / 0.93 | 8.6 | 112 / 127 |
| cell, 8 slots | 0.479 | 0.441 | TTFT | 5.65 / 6.16 s | 15.8 / 16.9 ms | 0.83 / 0.90 | 6.5 | 46 / 46 |
| cell, 32 slots | 1.000 | 1.000 | — | 0.18 / 0.32 s | 22.6 / 22.3 ms | 0.95 / 0.86 | 3.2 | 0 / 0 |
| cell, 64 slots | 1.000 | 1.000 | — | 0.34 / 0.54 s | 23.9 / 24.2 ms | 0.98 / 0.85 | 1.9 | 4 / 3 |

Reading:
- The LoRA path itself costs TPOT (10.5–13 ms base → 17–18 ms with adapters; 22–24 ms once more
  distinct adapters share each batch at 32–64 slots), but TPOT stays far below 50 ms everywhere.
- Failure is a slot-wait queue: requests whose adapter isn't resident wait for a slot. TTFT explodes,
  the waiting queue grows (58–127 requests), and KV sits half empty.
- Head adapters stay resident. At 4 slots, attainment by popularity is head 0.24–0.37, middle 0.11,
  tail 0.01–0.03.
- More slots move the bottleneck toward KV (vLLM KV peak 95–98 % at 32–64 slots) and raise TPOT.
- The two engines behave the same in every configuration, to within single-probe noise.

## Item 4. Correctness, redesigned

`bench/correctness/check.py` (method in DESIGN.md; C15, C16). Each arm uses 8 adapters at ranks 8–128,
4 passages, mixed batches, and decode rescored by HF. It also runs **10 adversarial rounds**: all 36
scoring targets in flight together with 32 filler requests (random adapters or the base model, longer
prompts), shuffled. That gives 10 repeats per target, so the maximum noise can be estimated.

| arm | **separation** (closest wrong / worst correct) | identity | worst correct | closest wrong | tolerance (secondary) | isolated repeat noise (δ) | **adversarial noise** (δ, per-item mean, max) | adversarial per-token max | decided / excluded (no power) |
|---|---|---|---|---|---|---|---|---|---|
| vLLM | **4.38** | all correct | 0.115 | 0.503 | 0.222 | 0.058 | 0.074 | 1.67 | 51 / 17 |
| vLLM `VLLM_BATCH_INVARIANT=1` | **5.83** | all correct | 0.090 | 0.527 | 0.117 | **0.000** | **0.000** | **0.000** | 51 / 17 |
| SGLang | **5.93** | all correct | 0.119 | 0.708 | 0.339 | **0.000** | 0.113 | 1.89 | 43 / 25 |
| SGLang deterministic | **4.94** | all correct | 0.104 | 0.514 | 0.111 | 0.000 | 0.000 | 0.000 | 51 / 17 |

- **Primary criterion: separation ≥ 2 and every correct item closest to its own reference.** All
  four arms pass, with 4.4–5.9× separation. Every correct item passes in every test (isolated, mixed,
  **320/320 adversarial**, decode isolated and mixed), and every decided negative control fails as
  it should, including alpha×2 (≥ 1.28).
- **The 0.237 question.** That repro value was a **per-token maximum** over 10 isolated repeats.
  The tolerance (0.184 then, 0.222 now) applies to the **per-item mean** over tokens. Under
  adversarial batches, single tokens deviate by up to 1.67 nats (vLLM) and 1.89 (SGLang). Per-item
  means deviate by at most 0.074 and 0.113. The worst correct mean residual, adversarial batches
  included, is 0.115 (vLLM), **so the 0.237 case passes**. A per-token criterion would not be usable.
- **SGLang:** isolated repeats are bit-exact (0.000), but repeats inside adversarial mixed batches
  vary by up to 0.113 per-item mean. This is reported as **measured noise under adversarial mixed
  batches**, not as a batch-composition finding (the minimal repro still shows nothing; STAGE0 E2).
  Deterministic mode removes it.
- **Undecided controls are excluded, not passed.** All exclusions are on the low-entropy code
  passage, plus 8 more on SGLang, whose larger noise raises its tolerance and with it the power
  threshold. That is a concrete reason to make separation primary rather than a multiple of noise (C16).
- **Adapters were not rescaled (C15).** Measured on real activations, relative output perturbation is
  9.1–9.4 % at every rank and KL(base‖adapter) is 0.28–0.44 nats per token on prose. That is already
  inside the reviewers' 5–10 % target (`results/*_hf_adapter-strength-bstd0.02`).
- **fp32 reference:** the HF reference has been float32 since stage 0. The bf16 HF run is kept as a
  reference for the error a bf16 implementation itself makes.
- vLLM's nondeterminism cause is published (arXiv:2611.10334, per the reviewers). It was not
  investigated further; `VLLM_BATCH_INVARIANT=1` is kept as a control arm (DESIGN.md).

## Item 8. SGLang's slow TTFT tail in the first probe

Each row is a fresh launch: equal_kv, the cell workload (Zipf 1.2 over 128), two 90 s probes after
the standard warmup (`matrices/stage0b-firstprobe.yaml`, `scripts/analysis/firstprobe_table.py`).

| cell | first probe: TTFT p99 | second probe: TTFT p99 |
|---|---|---|
| SGLang baseline, 2 then 4 req/s | **0.322 s** (2 req/s) | 0.141 s (4 req/s) |
| SGLang **order swapped**, 4 then 2 req/s | **0.233 s** (4 req/s) | 0.091 s (2 req/s) |
| SGLang, **one request to each of the 128 adapters** first | 0.115 s | 0.091 s |
| SGLang, **batch-size warmup** (1, 2, 4, 8, 16, 28, 54 concurrent) | 0.146 s | 0.091 s |
| vLLM baseline (contrast) | 0.090 s | 0.094 s |

- **Position, not rate.** Swapping the order moves the slow tail to whichever probe comes first.
  The slow requests sit in the probe's first seconds (the first-10 s maximum is close to the whole
  probe's maximum).
- **Touching every adapter once removes most of it** (0.322 → 0.115 s, near the second-probe level).
  The batch-size warmup removes much of it too (0.146 s), but it is **confounded**: its Zipf-sampled
  requests also touched 49 distinct adapters, which carry most of the popular traffic. Its batch sizes
  also fell short of the plan (28 and 54 instead of 32 and 64), a harness slip.
- **Reading:** most likely the cost of the first GPU load of each adapter in SGLang. A plausible cause
  is the first host→GPU copy with fp32→bf16 conversion, but that is a hypothesis, untested. vLLM shows
  no such effect. This is a server-side effect, unrelated to STAGE0's client send-lag spikes. That
  ruling-out of adapter first use still stands for the spikes.
- **Harness consequence:** touch every catalog adapter before the first scored probe (logged as C22
  below). One run per cell, so treat these as first impressions.


## Item 6. Dense goodput design (Zipf 1.2 cell, equal_kv)

Design (`matrices/stage0b-dense.yaml`, `bench/goodput.py:dense`):
1. Coarse bracket: 90 s probes, doubling from [8, 12], then bisection to 10 %.
2. 5 rates in 3 % steps around the bracket centre, 3 repeats each, in randomized order.
3. 300 s probes, with the first 60 s excluded from scoring.
4. Isotonic fit of attainment against rate; goodput = the 95 % crossing.
5. A 10 s-block bootstrap, 1,000 replicates.

Analysis: `scripts/analysis/dense_report.py matrices/stage0b-dense.events.jsonl <cell> [--include-first-chunk]`,
which collects every probe through the event log across resumes.

**vLLM** (all 15 dense probes run; the matrix was resumed 4×, and valid probes were reused each time):

| rate (req/s) | repeats usable (strict / +first-chunk) | attainment mean | sd (repeat-to-repeat) | range |
|---|---|---|---|---|
| 12.881 | 3 / 3 | 0.9675 | 0.0103 | 0.958–0.978 |
| 13.267 | 2 / 3 | 0.9492 | 0.0045 | 0.946–0.954 |
| 13.665 | 1 / 3 | 0.9184 | 0.0046 | 0.914–0.923 |
| 14.075 | 1 / 3 | 0.8742 | 0.0160 | 0.856–0.886 |
| 14.498 | 2 / 3 | 0.7964 | 0.0313 | 0.761–0.821 |

(mean / sd / range are over all usable repeats with `--include-first-chunk`)

- **Goodput (strict, 9 valid dense probes): 13.21 req/s, block-bootstrap 95 % CI [13.01, 13.55].**
  Including the 6 probes that were invalid *only* by the first-chunk rule (C23) gives
  **13.25 req/s, CI [13.04, 13.43]**. The threshold choice moves the estimate by 0.3 %.
- **Repeat-to-repeat spread:** the attainment sd at a fixed rate is 0.5–1.6 points below the knee and
  3.1 points well past it (14.5 req/s). The goodput CI half-width is about ±1.5 % with 15 × 300 s
  probes. This is the number to size H100 repeats with: on this box, 3 repeats × 5 rates resolve
  goodput to roughly ±0.2 req/s.
- **The coarse search overstated goodput.** Stage 0 and the coarse phase reported 13.45 req/s, a grid
  point that passed in 90 s probes (97.7–98.6 %). In 300 s probes with 60 s excluded, attainment is
  already below 95 % at 13.27 req/s. **Short probes overstate goodput by about 1.5–2 %**, because near
  the knee the queue keeps growing beyond 90 s (several dense probes are flagged non-stationary). The
  reviewers were right that the grid, not the engines, decided "13.45 for both".
- **Probe validity:** of the first 15 dense probe runs, 4 failed the send-lag gate and 6 the first-chunk
  rule. The send-lag failures came from a harness bug, fixed at 06:05 (below), and those probes were
  rerun. The first-chunk failures are an engine effect: vLLM coalesces two tokens into the first chunk
  for 1.0–2.0 % of requests near the knee, against 0.2 % at 13.09 req/s. That makes the 1 % rule
  borderline at saturation (C23); hence the sensitivity row above.

**SGLang: cut short by the 07:45 deadline.** The coarse bracket is the same as vLLM's (13.09–14.27).
Only 4 of 15 dense probes ran, all in the randomized order's first slots:

| rate | SGLang attainment (300 s, first 60 s excluded) | vLLM, same rate |
|---|---|---|
| 12.881 | 0.994, 0.980, 0.987 (mean **0.987**, sd 0.007) | 0.958, 0.966, 0.978 (mean **0.967**, sd 0.010) |
| 13.267 | 0.969 (1 repeat) | 0.946, 0.948 (and 0.954, excluded under C23) |

- Both tested rates are above 95 %, so the crossing lies **above the tested grid**. **SGLang's goodput
  is ≥ 13.27 req/s, a lower bound**, against vLLM's 13.21 [13.01, 13.55]. At 12.88 req/s SGLang is
  ~2 points higher, more than twice either engine's repeat sd. That is one cell on a debug box, not a
  ranking. The remaining 11 probes can be resumed (`bench.matrix matrices/stage0b-dense.yaml`
  reuses the 4).
- The run's `dense.json` (computed in-process) and the event-log analysis agree for vLLM: 13.205 req/s.


## Bugs and surprises found tonight

- **vLLM 0.34's `/metrics` has unbounded label cardinality in `vllm:lora_requests_info`.** It keeps
  one series per distinct running/waiting adapter set ever seen: **9,862 series, 2.8 MB per scrape**
  after about 30 minutes of Zipf traffic over 128 adapters. That is a problem for any Prometheus
  deployment. For us it was the root cause of the long-probe send-lag failures: the in-process
  scraper parsed it every second while holding the GIL (~27 ms). Fix (C26): scrape from a separate
  process and keep only the series in use. After the fix, p99 send lag is ≤ 1 ms at 13–14.5 req/s.
  Two wrong hypotheses were tested and recorded first: GC (C25) and page-cache reclaim (refuted
  with /proc/vmstat and PSI).
- **vLLM coalesces two tokens into the first stream chunk** for 0.2 % of requests at 13 req/s and up
  to 2 % near saturation. TTFT for those requests is measured at token 2 (C23).
- **The coarse goodput search overstates goodput by ~1.5–2 %** with 90 s probes (item 6).

- **SGLang's decode stalls are about 2× longer than vLLM's, in every configuration.** p99 over requests
  of each request's largest inter-token gap, vLLM vs SGLang: base model only 0.044 / 0.125 s; single
  adapter 0.059 / 0.155 s; uniform-16 0.064 / 0.305 s; the cell 0.118 / 0.256 s; uniform-128
  0.119 / 0.515 s. Mean TPOT is almost the same (≤ 3 ms apart), so this is about the stall tail, not the
  average. It is consistent with the one scheduler knob not equalized (C18): SGLang doesn't mix prefill
  chunks into decode steps by default, so running decodes pause while a prefill batch runs. **Not
  tested.** The control arm is SGLang `--enable-mixed-chunk`. TPOT-based SLOs hide this; a p99-gap or
  "time between tokens" SLO would expose it.

- **Stationarity blind spot** for probes that saturate within seconds. Fixed (C21).
- **equal_kv does not equalize memory:** SGLang needs ~1.07 GiB more for the same KV, and the LoRA
  pool grows with slots (64 slots → 10.7–10.9 GiB on both).
- **vLLM `--max-cpu-loras` defaults to `--max-loras`.** Harmless here, because every run set 128
  explicitly, but it's a trap for anyone benchmarking with defaults and a large catalog.
- **vLLM's `lora_requests_info` running-set changes count batch membership, not GPU loads** (2.7/s even
  when all 16 adapters fit). It isn't a load counter. Neither engine exposes one.
- **The binding matrix's `git.json` records a later commit than the code it ran** (the process started
  at `824c316`). Recorded here; see also "Open items".

## Open items

- **Finish SGLang's dense design** (11 of 15 probes left; resume reuses the 4 done). Then run both
  engines' dense design with the first-chunk rule decided (C23: 1 % is borderline near the knee) and
  with adapters pre-touched (C22).
- The client-side send lag was entirely explained by the scraper (C26). C25 (GC kept on) stays,
  but it fixed nothing.
- **O1** (from STAGE0) is still open: is a Windows game visible from WSL2's NVML? It needs the owner.
- A slot-load counter would need engine instrumentation (neither engine exposes one). Simulated LRU
  misses are the proxy.
- `git.json` should record the commit at process start, not at cell start. A small harness fix,
  not done tonight.
- Run SGLang `--enable-mixed-chunk` as a control arm to test whether it explains the 2× decode stalls.
