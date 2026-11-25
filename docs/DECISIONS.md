# Decisions

This is a log of harness and methodology decisions. **Standing rule (owner, 2026-11-24):** for
harness and methodology choices, Claude takes its own recommended option, records it here with the
alternatives it rejected, and continues. The owner reviews this file and reverses anything they
disagree with. Work stops only for money, accounts, publishing or outside contact, whether the
machine is free, deleting data, or evidence of genuinely foreign load.

Each entry gives the date, who decided, the decision, the alternatives rejected, and a one-line rationale.

## Owner decisions

**D1. Guard memory limits come from the desktop's own noise.** 2026-11-24, owner.
Each cell starts with a 60 s idle sample. Baseline = window maximum; limit = swing + 256 MiB;
every number is recorded with the run.
Rejected: a fixed 768 MiB limit (a guess); keeping 256 MiB (the desktop alone swings 367 MiB).
Rationale: the threshold follows the noise actually measured on the machine at that time.

**D2. Equal memory budget = equal memory under load.** 2026-11-24, owner.
After warmup, a high-water burst is sent and the budget is calibrated so the *loaded peak* is about
10 GiB. The guard reference is taken after the burst.
Rejected: calibrating at ready and taking the guard reference after the burst (SGLang would keep
~1.3 GiB extra); leaving it as it was (SGLang trips the guard under load).
Rationale: the comparison is meant to give both engines the same memory while they serve traffic.
**Consequence:** every run before this decision (the four goodput searches of 20:17–21:00 PST,
2026-11-24) had SGLang holding ~1.3 GiB more than vLLM under load.

## Claude decisions (owner to review)

**C1. Write our own load generator; don't extend inference-perf.** 2026-11-24. The full reasoning is in DESIGN.md.
Rejected: forking inference-perf and replacing its timer, payload, routing and reporting.
Rationale: about 150 of its 45k lines would survive, so we'd be maintaining a heavy fork for little reuse.

**C2. High-water procedure (revised the same night).** 2026-11-24.
Phase 1: 128 concurrent requests (2 × max batch), 1,024 input / 64 output tokens, adapters uniform.
Phase 2: **the cell's own workload** (its lengths and sampler) open-loop at 32 req/s for 12 s,
drained to completion. Peak = the maximum NVML total over both phases and the idle windows after them.
Tolerance 0.35 GiB, at most 2 relaunches.
First version (burst only) rejected after a guard check: the burst raised SGLang only +174 MiB,
then steady cell traffic added +974 MiB within 4 s (`results/*_sglang_guardcheck5-r16`). Mixed
chunked-prefill + decode steps allocate memory that a pure burst doesn't.
Also rejected: a fixed engine-specific offset (it would hide drift).
Rationale: a cell launches its own engine anyway, so calibrating under that cell's own traffic is
exact for it. The guard margin catches anything beyond.

**C3. The post-run guard check uses the window minimum.** 2026-11-24.
Rejected: the window maximum (a single compositor spike would trip it).
Rationale: memory a game holds persists after our engine exits; momentary spikes don't.

**C4. The correctness check and the reproduction scripts calibrate at ready, not at the loaded peak.** 2026-11-24.
Rejected: a loaded-peak calibration for them too.
Rationale: they measure logprobs and determinism, not performance, so memory equality under load
doesn't affect what they find. They still run the guard's desktop calibration and post-run check.

**C5. The correctness statistic is the adapter delta, not absolute logprobs.** 2026-11-24.
Rejected: absolute mean|Δlogprob| against HF fp32, which let 9/64 negative controls pass because
the engine's base-model bf16 error is ≈0.06 nats.
Rationale: lp(adapter) − lp(base) on the same tokens cancels the shared base-model error, so the
check isolates the adapter.

**C6. Correctness tolerance = max(3 × per-engine floor, 0.005).** The floors are the engine's repeat
noise on the delta and its base-model error against HF fp32. 2026-11-24.
Rejected: including HF's bf16-vs-fp32 delta error in the floor. It isn't an engine measurement and it
inflated the tolerance to 0.30; it is reported as a reference instead.
Rationale: the owner asked for a noise floor measured per engine.

**C7. Underpowered negative controls are reported, not counted as passes.** A pair counts as
underpowered when its effect size is < 2 × tolerance. 2026-11-24.
Rejected: counting them as passes, or dropping the low-entropy code passage.
Rationale: a control that can't fail proves nothing. Keeping the code passage shows the power check working.

**C8. Pinned normalized config beyond what the task asked for.** Decode CUDA-graph max batch =
max_batch_size in both engines; prefill chunk (`max_batched_tokens`) = 2048 in both; GPU LoRA slots
16 and CPU slots 128 in both. 2026-11-24.
Rejected: engine defaults (SGLang captured decode graphs only up to batch 8 by default, vLLM up to its own cap).
Rationale: these knobs change throughput a lot and are easy to pin.

**C9. Client measurement choices.** 2026-11-24. TTFT = the first streamed chunk that has `choices`.
Send time is taken inside the request task. Python GC is disabled during dispatch. The dispatcher
sleeps until 1.5 ms before the scheduled time, then spins. A single asyncio process is used.
Rejected: a multi-process client like inference-perf (not needed: p99 send lag stayed ≤ 1.2 ms at
16 req/s); TTFT from the first non-empty text (random-token prompts can produce empty text deltas).
Rationale: these are the simplest choices that pass the 5 ms send-lag gate with a wide margin.

**C10. Prompts are random IDs from the ordinary vocabulary, distinct per request.** 2026-11-24.
Rejected: text from a corpus (it needs a dataset download, and decode → encode doesn't give an exact length).
Rationale: the input length is exact by construction and verified via `usage.prompt_tokens`; prefix
caching is off anyway.

**C11. Goodput search procedure.** Bracket by doubling, bisect geometrically to 10 %, at most
12 probes, server kept up across probes. An invalid probe is retried once, then the search ends as
undetermined. A guard trip aborts the search with no retry. 2026-11-24.
Rejected: restarting the server for each probe (that adds startup and JIT effects instead of removing them).
Rationale: cheap, and the result's precision is stated.

**C12. Synthetic adapter strength.** b_std = 0.02 at rank 16, scaled by √(16/r) so that the size
of the update doesn't depend on rank. 2026-11-24.
Rejected: PEFT's default init (B = 0, a no-op adapter); the same b_std at every rank (rank-64
adapters would be 2× stronger).
Rationale: text stays coherent but changes measurably at every rank in the census mix.

**C13. The calibration step is a secant, with up to 4 relaunches.** 2026-11-25.
After the first miss: shift the knob by −error. After that: a secant through the last two attempts,
with the slope clamped to [0.5, 3].
Rejected: the original slope-1 step with 2 relaunches. On SGLang at Zipf 0.8 it failed to converge
(13.70 → 9.03 → 10.55 GiB; `results/20261125T085612Z_*`, which is kept and flagged
`calibrated=False`). Also rejected: widening the 0.35 GiB tolerance.
Rationale: SGLang's loaded peak rises 1.3–1.6 GiB per knob GiB and is noisy; a secant follows the
measured slope.

**C14. Reproducibility is reported at the search's own resolution.** 2026-11-25.
Old and new searches are compared at the same rates, by SLO attainment, and by goodput.
Rejected: claiming exact reproducibility because the goodput values match. The search visits the
same fixed set of rates, so equal goodput only means the two runs agree to within one 10 % bracket.
