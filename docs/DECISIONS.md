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

**C15. Synthetic adapters are not rescaled; pairs without power are excluded.** 2026-11-25.
Measured on real activations: relative output perturbation ‖ΔW·x‖/‖W·x‖ = 9.1–9.4 % at every rank
(8–128), and mean KL(base‖adapter) = 0.28–0.44 nats/token on prose
(`results/*_hf_adapter-strength-bstd0.02`). That is already inside the reviewers' 5–10 % target. All
underpowered pairs were on the code passage, which the model predicts almost perfectly.
Rejected: rescaling b_std, which wasn't needed; dropping the code passage, which still serves the
correct-adapter tests.
Rationale: fix the counting, not the adapters. Underpowered negative controls are excluded from all
counts and reported separately, never shown as passes.

**C16. The primary correctness criterion is separation.** 2026-11-25.
Pass requires (closest decided wrong) / (worst correct) ≥ 2.0, *and* every correct item closest to its
own reference. The per-engine tolerance (3 × noise floor, now including adversarial mixed-batch noise)
is a secondary criterion that must also hold.
Rejected: tolerance alone (as the reviewers noted, it depends on the engine's own noise).
Rationale: separation measures directly whether the right adapter can be told apart from the wrong ones.

**C17. Stationarity rule and its use.** 2026-11-25.
Windows of 10 s. A probe is non-stationary if, comparing the last third of windows with the first
third, TTFT p50 rises by more than 50 % *and* by more than 0.2 s, or the engine's mean waiting queue
rises by more than 2× *and* by more than 2 requests. In a goodput search, a non-stationary probe counts
as a **fail** (the rate is above what the engine sustains). It is not an invalid probe, because that
would abort every search at its first overload probe. Fixed-rate diagnostic probes report the flag.
Rejected: invalidating non-stationary probes outright.

**C18. Scheduler design knobs stay at engine defaults.** 2026-11-25. SGLang `--enable-mixed-chunk`
stays off; vLLM mixes by design.
Rejected: forcing mixed chunking in SGLang, which would change the scheduler under test.
Rationale: equalize capacity knobs, not algorithms. The difference is recorded in DESIGN.md.

**C19. equal_kv target = 30,720 tokens.** 2026-11-25.
That is 480 × 64-token blocks, about 3.28 GiB. It is below the smallest capacity seen for either
engine at a 10 GiB loaded budget (SGLang 31,410), so both fit inside the same 10 GiB cap.
Rejected: vLLM's 46k, which SGLang can't fit within 10 GiB.

**C20. Binding-constraint probes.** 2026-11-25. Fixed rate 13 req/s (just below the stage-0 knee of
13.45), 60 s each, equal_kv arm. With 16 slots: base model only, a single adapter, uniform over 16,
uniform over 128, and the cell (Zipf 1.2 over 128). Slot sweep 4 / 8 / 32 / 64 with the cell workload.
Rejected: a goodput search per configuration, which there is no time for tonight.
Rationale: at a fixed rate near the knee, the attainment and failing SLO term show which constraint binds.

**C21. Stationarity also compares against the first window.** 2026-11-25.
Added: non-stationary if the last-third TTFT p50 is more than 1.5× *and* more than 0.2 s above the
**first 10 s window**. The first-third rule missed SGLang's uniform-128 probe, which saturated within
about 2 s (TTFT windows 1.92 → 3.24 … 3.11 s; first third vs last third only 1.31×). Applied post hoc,
uniformly, to every stage-0b probe (`scripts/analysis/stage0b_report.py`); the binding matrix ran
with the old rule.
Rejected: an absolute queue threshold (it depends on max batch size and rate).

**C22. Touch every catalog adapter before the first scored probe (proposed; not yet the default).** 2026-11-25.
Item 8: SGLang's first-probe TTFT tail (p99 0.32 s vs 0.09–0.14 s later) follows probe *position*, and
almost disappears when every adapter gets one request first. vLLM shows nothing similar.
Rejected: excluding the first probe from goodput searches (it wastes a probe and hides the effect).
Rationale: first-use costs are real, but they belong in a cold-start measurement, not mixed into
steady-state probes. Not applied tonight, so tonight's runs stay comparable with each other.

**C23. Multi-token first chunks: up to 1 % of a probe's requests is tolerated.** 2026-11-25.
vLLM occasionally coalesces two tokens into one stream chunk: 2 of 1,149 requests at 13.09 req/s
(`results/20261125T130113Z_vllm_stage0b-dense-…/probes/*13.0861*`). Under the strict rule that
invalidated the whole probe, and the search's single retry would very likely have hit it again,
ending the dense search as undetermined. For such requests TTFT is measured at their 2nd token, so
it is overstated, which is conservative. They are counted (`n_first_chunk_not_one_token`) and keep
their measured TTFT. Above 1 % the probe is invalid.
Rejected: strict invalidation (statistically certain to fire at high rates); ignoring the case (the
proof that TTFT is the first token must stay explicit).
Rationale: a 0.2 % measurement wrinkle that can only hurt the engine shouldn't void a probe.

**C24. Client send-lag failures in 300 s probes: continue, exclude, investigate afterwards.** 2026-11-25.
vLLM's dense probe at 12.88 req/s (repeat 1) failed the send-lag gate: p99 7.1 ms. Spikes over 5 ms
grow through the probe (1 per 30 s window early, 15 in the last), maximum 42 ms. The guard saw no
foreign load (≤ 0.49 foreign cores, 0 % steal, 0 MiB growth, 0 % idle utilization) and the client
used 0.07 cores. It never appeared in 90 s probes.
Rejected: stopping (this isn't foreign load per the guard); restarting the client mid-run with a
guessed fix (it costs a relaunch, and the cause is unknown).
Rationale: the gate already excludes these probes from the fit. Their count is reported, and the
cause (GC disabled for 300 s? host scheduling invisible inside WSL?) is an open item.

**C25. Keep GC enabled in the client, with gc.freeze().** 2026-11-25. Supersedes the GC part of C9.
Three consecutive 300 s vLLM dense probes failed the send-lag gate, and it got worse each time
(p99 1.5 → 7.1 → 15.9 ms). Spikes came in 1–3 s clusters, uncorrelated with in-flight streams
(r ≈ 0). The client's RSS reached ~1 GB with only ~0.9 GB of RAM free, the rest page cache. The
working hypothesis is allocation stalls on page-cache reclaim while GC is disabled. The matrix was
stopped and resumed, reusing valid probes.
Rejected: keeping GC disabled (fine for 90 s probes, not for 300 s ones); continuing unchanged (most
of the dense design would have been invalid).
Rationale: collections over young objects only are sub-millisecond, so they cost far less than the
stalls. **Unverified: whether this removes the spikes is measured by the resumed run itself.**
  **C25 update (05:55 PST).** The memory-reclaim hypothesis is **refuted**. During a failing probe,
  10 s of `/proc/vmstat` showed 0 pages scanned or stolen (kswapd and direct), 0 allocation stalls and
  0 swap I/O. `/proc/pressure/{memory,cpu}` were 0.00. With GC enabled, the first two 300 s probes were
  clean (p99 1.16 ms); the third failed again (p99 7.1 ms, spikes spread over the whole probe). The
  stalls are not visible to Linux. The remaining candidate is host or hypervisor scheduling of the WSL
  VM, which shows no steal time. That is an inference by elimination, not evidence of foreign load, so
  the run continues and invalid probes are excluded. C25 stays: it is harmless and maybe partly helpful.

**C26. The /metrics scraper runs in a separate process and parses only the series it uses.** 2026-11-25 06:05 PST.
**This was the real cause of the long-probe send-lag failures (C24, C25).** vLLM 0.34's `/metrics` had
grown to 2.8 MB / 10,517 lines, 9,862 of them `vllm:lora_requests_info`: one series per distinct
running/waiting adapter set ever seen, an unbounded label-cardinality bug. The in-process scraper
regex-parsed all of it every second, holding the GIL for ~27 ms, which stalled the asyncio dispatcher.
The size grows during a run, so stalls grew through and across probes. Early and short probes were
clean. Fix: a `spawn`ed scraper process, line filtering by name prefix, and only the newest
`lora_requests_info` series (its value is the last-update timestamp).
Rejected: longer scrape periods (the stalls would remain); dropping the scrape (KV usage is required).
All dense probes invalidated by send lag before 06:05 are kept and listed in STAGE0B.

**Owner, 2026-11-25:** C15–C26 accepted. **C22 is now the default** in `bench/matrix.py`. Every cell
runs one untouched **cold-catalog probe** (90 s at the cell's first rate, key `cold:<rate>`; only the
16 warmup adapters have been used), reported separately in `result.json["cold_catalog"]` and never
used by a search or fit. It then sends one request to every catalog adapter, then runs the scored
probes. Disable with `prep: {touch_all_adapters: false}` or `cold_probe: false`.

**C27. Draft full design and a ~10 % rehearsal (owner to review).** 2026-11-25.
Full design: 2 engines × 2 models (Qwen3-8B, Llama-3.1-8B-Instruct) × 5 catalogs (r8, r16, r32, r64
all-linear, census mix; 128 adapters each) × 4 popularity settings (uniform, Zipf 0.8, Zipf 1.2,
drift) × 3 arrival processes (Poisson, Gamma CV 2 and 4) × 2 length pairs (512/128, 2048/256) =
480 cells. Rehearsal: one factor at a time around the centre point (r16, Zipf 0.8, Poisson, 512/128)
= 11 conditions × 4 engine/model pairs = 44 cells (9.2 %), each with the dense design, cells shuffled.
Estimate (`scripts/stage1/estimate.py`): ~100 min per cell, **73.5 h for the rehearsal and ~800 h for
the full design on one L40S**.
Rejected: a random 10 % fractional factorial (main effects would be confounded, and a rehearsal should
check each factor once).

**C28. Stage-1 L40S config: equal_kv = 98,304 tokens; budget 40 GiB; max batch 128; max length 4096.** 2026-11-25.
KV is 13.5 GiB on Qwen3-8B (147,456 B/token) and 12 GiB on Llama-3.1-8B (131,072 B/token). It is
the same for every catalog, so the census mix's rank-128 GPU slots (16 × ~0.7 GiB) still fit next to
~15 GiB of weights on 48 GB.
Rejected: a per-catalog KV target (it would confound catalog with KV capacity).

## Task 5: direction change and the baseline pilot (2026-11-25)

**Direction (owner, after a three-reviewer council).** The slot-versus-KV result is already published as
the "LoRA residency cliff" (CLIMB, ICML 2026, github.com/maxsignalll/CLIMB_artifact: vLLM, Qwen2.5-7B,
rank 128, 8 adapters, K=4), so our slot sweep becomes a replication and extension that cites CLIMB. The
vLLM /metrics growth is a cited caveat, not a finding. Generic "pitfalls of benchmarking LLM serving" is
covered by arXiv 2507.09019, 2605.24217 and 2611.05991. New spine: "vLLM" as a multi-LoRA baseline means
at least five configurations (companion study, docs/BASELINES.md); the paper measures how much that
choice changes results on identical workloads, re-baselines 2–3 published speedups, and ships the
workload package and adapter census. Leaderboard, LMDeploy and TensorRT-LLM are dropped; SGLang stays as
one reference point. Standing GPU window: 22:00–08:00 PST nightly, no engine launches outside it.

**C29. Merged/swap routing: static partition, FCFS with pull-forward, drain before swap.** 2026-11-25.
Adapter i is owned by copy i mod k (dLoRA's replicated baseline: model i -> engine i // per_group). On a
copy, requests run in FCFS order. While the queue head is for the resident adapter, every queued
request for that adapter is dispatched, including ones behind other adapters. When the head needs another
adapter, dispatch stops, in-flight requests drain, the copy swaps, and continues. A request never jumps a
head that is already waiting, so no starvation.
Rejected: strict FCFS without pull-forward (a swap per alternation, needlessly worse than any real
deployment); greedy "serve the biggest queue" (starves the tail under Zipf); dynamic placement across
copies (better, but no paper did it; it would be our own new system, not a literature baseline).

**C30. Equal total GPU memory across baselines: memory arm equal_knob at the same budget.** 2026-11-25.
Pilot: 12 GiB total for every configuration. native and base get gpu_memory_utilization = 12 GiB/total;
merged gets 12 GiB/k per copy (k = 2 on stage 0); swap gets 12 GiB. KV capacity is whatever is left
and is reported per cell. The merged configuration's cost (k copies of the weights) is exactly what it
pays in a real deployment and what S-LoRA charged it.
Rejected: equal KV tokens (would give merged k× the memory of native and hide the copy cost);
equal_loaded calibration (the pool is k processes; calibrating each is k× the relaunches for no
change in the conclusion).

**C31. A request unfinished at the drain timeout is an SLO failure, not an invalid probe.** 2026-11-25.
Overloaded configurations (model swap) leave requests queued at the end of a probe. They fail the SLO
(class "error") and are counted in `n_drain_timeouts`. Every other error (HTTP, swap failure, client
error) still invalidates the probe. Rejected: invalidating (the goodput search could never bracket an
overloaded configuration); dropping them (would inflate attainment).

**C32. Goodput search descends when the lower bound fails; slow configurations get longer probes.**
2026-11-25. If the first probe fails, the search halves the rate until a probe passes, down to a floor
(`min_rate`, default lo/64), then bisects as before. A goodput below the floor is reported as
"below the floor rate". Dense and coarse probes last at least `min_requests / rate` seconds (pilot: 30
requests), so a 0.25 req/s probe still holds 30 requests. Rejected: hand-tuned lower bounds per cell
(the configurations differ by orders of magnitude, and a wrong guess wastes a probe budget).

**C33. Pilot design (owner spec, sized to one night).** 2026-11-25.
Qwen3-1.7B, r16 all-linear, 1/20/128 adapters × Zipf 0.8/1.2, configurations native, base, merged,
swap; 15 cells (base once: it does not depend on the catalog; at n = 1 merged = swap). Dense
goodput with 3 repeats but 4 grid points × 60 s probes (first 15 s excluded) instead of the Stage-0B
5 × 300 s, coarse probes 45 s; closed-loop throughput at concurrency 8 and 32 for 60 s; 512/128
tokens; TTFT 1 s / TPOT 50 ms; drain timeout 120 s. About 27 min per cell, 6.75 h. Cells run in
priority order (n = 20 and n = 128 at Zipf 1.2 first). The GO criterion is the owner's (spread ≥ 1.3×
somewhere); PILOT.md also reports it without the swap configuration, which would meet it trivially.
Rejected: the full Stage-0B dense design (25 h for 15 cells).

**C34. Old vLLM releases on this box: static inspection first, runtime test in the GPU window.** 2026-11-25.
Releases before 0.9 have no sm_120 code in torch (no CUDA 12.8 build before torch 2.7). 0.9.0.1 with
torch 2.7.0+cu128 has sm_120 torch and JIT-able vLLM kernels, but its FlashAttention-2 build has no
sm_120 code. The versions-smoke matrix runs 0.34.0, 0.29.0 (the release ServerlessLoRA used), and
0.9.0.1 with the default backend and with Triton attention. Releases before 0.9 (every 2023–2024 paper)
need an A100 or L40S. Rejected: forcing an old release onto sm_120 with a newer torch (ABI mismatch;
it would no longer be the release the paper ran).

## 2026-11-25 owner change: tonight's GPU window is 00:00-08:00 PST
Machine busy until midnight. Night chain starts 00:05 PST, engine launches stop by 07:45. Priority if the
window is short: old-release smoke test, then pilot native/merged/base cells, swap cells last; the SGLang
dense cell is skipped tonight. pilot.yaml reordered accordingly (cell definitions unchanged).

## C35 (2026-11-26, 00:40 PST): pre-launch idle memory limit 2560 -> 3072 MiB
At 00:35 the GPU sat at 2590-2611 MiB with 0 % utilization and no process of ours; the owner confirmed the
machine is free. Static desktop memory at 0 % utilization does not touch the 12 GiB engine budget (the 16 GiB
card leaves room), so the absolute pre-launch limit is raised to 3 GiB. Unchanged: the 5 % utilization limit,
the per-probe idle-window checks, the in-run memory-rise limit (desktop swing + 256 MiB) and the post-run
residual check. Every run now records the pre-launch foreign memory level (`foreign_mem_mib`, the max of the
60 s calibration window, no engine of ours running) and the limit in force, in engine.json `guard_calibration`.
Rejected: keep 2560 (blocks a free machine on static desktop memory alone); a relative limit off a daytime
reference (the desktop level drifts between sessions, so there is no stable reference); raising the 5 % util
limit (utilization is the signal that a game or other GPU work is actually running).
Owner note: harness thresholds like this are mine to decide without waiting for a go.

## C36 (2026-11-26, 00:55 PST): send-lag gate counts late sends instead of reading p99 directly
The v0.34.0 smoke probe (4 req/s, 60 s, n = 239) was invalidated at p99 send lag 6.5 ms > 5 ms with p95 0.6 ms:
at n = 239 the p99 is the 3rd-worst send, and isolated 7-13 ms event-loop hiccups appear in valid large probes
too (stage0b max 9.7-13 ms at p99 ~1 ms). The merged and swap pilot cells probe at 0.1-2 req/s, where one hiccup
would invalidate every probe. New rule: invalid if more than max(1 % of sends, 5) sends are late by > 5 ms.
Identical to the old p99 gate for n >= 500. Each summary records n_late_sends and late_sends_allowed.
Rejected: a looser fixed limit (would hide a genuinely overloaded client at high rate); a limit scaled to the
mean inter-arrival gap (lag matters in absolute terms for TTFT, not relative to the gap); leaving it (would make
the low-rate cells undeterminable). The v0.34.0 smoke probe stays recorded as invalid under the old rule; under
C36 it would be valid (5 late sends of 239, 5 allowed; worst 10.1 ms).

## C37 (2026-11-26, 01:00 PST): pinned old vLLM venvs get an in-repo CUDA_HOME
vLLM 0.29.0 on WSL2: (1) its V2 model runner needs pinned host memory for UVA buffers and vLLM turns pinned
memory off on WSL2 unless VLLM_WSL2_ENABLE_PIN_MEMORY=1 (0.34.0 falls back to pageable memory instead);
(2) with that set, FlashInfer's top-k/top-p sampler JIT-compiles at the first sample and needs nvcc. The venv has
the nvidia/cu13 nvcc wheel, so the harness gives engines launched from a pinned venv (engine_venv) the same
in-repo CUDA_HOME it already builds for SGLang (bench/engines/sglang.py:make_cuda_home). The main 0.34.0 venv is
unchanged, so pilot cells are unaffected. Smoke cells: v0.29.0-pin-cudahome (V2 runner, the release default),
falling back to v0.29.0-v1runner. Rejected: disabling the FlashInfer sampler (changes the release's default
path); a system CUDA toolkit (outside the repo).
v0.9.0.1 does not start on sm_120: Triton 3.3.0 (pinned by torch 2.7.0) fails to compile vLLM's LoRA shrink
kernel (TritonGPUAccelerateMatmul pass). The TRITON_ATTN cell will most likely fail the same way, since the
failing kernel is the LoRA op, not attention. Swapping Triton for a newer one would no longer be the 0.9.0.1 release.
Addendum (01:05): the CUDA_HOME cell then failed with "CUDA compiler and CUDA toolkit headers are incompatible":
the 0.29.0 venv had resolved nvidia-cuda-nvcc 13.5.37 against cuda-toolkit 13.2.1 / torch cu132 (my install
error). Pinned nvidia-cuda-nvcc==13.2.78 (the main venv's pairing); lockfile updated. v0.29.0-v1runner failed
the same way before the pin. v0.9.0.1-triton failed differently from v0.9.0.1: torch.compile "failed to get
the hash of the compiled graph" (inductor), before any LoRA kernel ran. The pilot was interrupted (SIGINT,
engine shut down cleanly) 3 min into its first cell to run the 0.29.0 retry first, per the owner's priority.

## C38 (2026-11-26, 01:45 PST): our own swap transient widens the in-run memory allowance; late sends are flagged, not invalidating, for merged/swap
The pilot stopped at 01:38 (exit 3) in merged-n20-z1.2's cold probe: GPU memory grew 846 MiB above the
post-warmup reference (limit 256). Not foreign load: utilization was 0 % in both idle windows, the post-run
residual was -353 MiB, and the 1 s memory trace shows 600-800 MiB spikes that coincide with the proxy's swaps
(49 reload_weights in the probe) and fall back to the reference between them. vLLM's reload_weights stages
weights on the GPU and frees them afterwards. This was the anticipated harness gap (HANDOFF: "if the guard trips
on swap memory, it is a harness bug"). Fix: after registration, PoolEngine.measure_swap_transient forces two
swaps per copy while sampling memory at 20 Hz; the measured peak over the pre-swap level is added to the
in-run allowance (swing + margin + transient) for that cell, and recorded (engine.json swap_transient,
summary guard.swap_transient_allowance_mib). Unchanged: the 5 % idle-utilization check, the post-run residual
check, and every limit for native/base cells. The budget is not recalibrated for the transient (it exists only
during a swap); PILOT.md reports ready + transient as the merged/swap peak (native's loaded peak was 12.37 GiB
on a 12 GiB budget; merged 11.59 GiB ready).
The same probe had 14 of 355 sends late (one 810 ms stall at t = 19.7 s, others 7-27 ms), with the host at
~2 of 24 cores. The merged checkpoints for 20 adapters (68 GB) exceed the 21 GB page cache, so each swap reads
3.4 GB from disk; swaps that normally take ~2 s took 12-19 s at the same moments, consistent with a VM-wide
WSL2 stall that delays client and engine alike. That cost is inherent to the merged/swap baselines on this box,
and invalidating on it would leave those cells without a number. For merged/swap cells only (matrix
`send_lag_gate: record`, default for those baselines), late sends are recorded in `send_lag_flag` and the probe
stays valid; PILOT.md flags every such probe. Native/base keep the invalidating gate (C36).
Rejected: raising the absolute limits for all cells (would blind the guard to a game during native runs);
treating the trip as foreign load and stopping the night (contradicted by the evidence above); pre-loading
merged checkpoints into RAM (68 GB does not fit 27 GB); dropping merged/swap from the pilot (they are the spine).
Addendum (01:55): the second attempt tripped at 1340 MiB > 922 in the rate-1 coarse probe (utilization 0 % in
both idle windows, post-run residual -150 MiB). 1340 = 2 x 666: both merged copies reloaded at the same time,
while the warmup measurement forced swaps one copy at a time. The allowance is now k x the single-copy transient.

## C39 (2026-11-26, 02:10 PST): owner cell order and a 30 min wall cap for swap-heavy cells
Owner: merged with 20 adapters on 2 copies reloads weights constantly, so like model swap it clears 1.3x
trivially; GO is decided by the comparisons with no reloads. New pilot order, applied at the next cell boundary
(the running merged-n20-z1.2 is not interrupted): base, native-n1, merged-n1, native-n128-z1.2 (with the finished
native-n20-z1.2: native vs bare base at 1/20/128, merged vs native at 1), then native-n20/n128-z0.8, then every
swap-heavy cell (merged with n > copies, and swap), each with `wall_cap_min: 30`. A capped cell runs its
closed-loop throughput first, then the goodput search; at the cap the cell ends as cell_done with `truncated`,
keeping its valid probes (PILOT.md reports the coarse bracket of a truncated search). merged-n20-z1.2's cap is
counted from its first attempt with the corrected harness (01:53:38), and scripts/pilot_switchover.sh enforces it
for the old-code process. PILOT.md reports three spreads: all configurations; without model swap; without any
cell that reloads weights during the run. Rejected: interrupting merged-n20 now (owner said not to); counting the
cap from 01:32 (the first two attempts ended on harness bugs, not on the cell's own cost).
Addendum (02:20): the merged-n20-z1.2 closed-loop probe tripped the guard at 772 MiB because closed_probe ran
its own guard evaluation without the C38 transient allowance (fixed: same allowance). Idle windows 0 %, post-run
residual -18 MiB. merged-n20-z1.2 was then 27 of its 30 min in; its goodput search had already ended (all of
4/2/1/0.5 req/s failed; 0.25 invalid twice), so it is recorded as truncated without closed-loop throughput, and
the pilot restarts in the owner order.

## C40 (2026-11-26, 05:35 PST): the swap proxy drops requests whose client left; probes wait for a quiet engine
05:26: swap-n20-z1.2's cold probe tripped the guard on idle-window utilization (9 % > 5 %). Memory was within
the allowance and the post-run residual was 0. Cause, ours: 9 requests hit the client's drain timeout while
queued in the proxy; aiohttp >= 3.9 does not cancel a handler when its client disconnects, so the proxy kept
those requests queued and swapped models for them after the probe ended, inside the post-probe idle window.
Fixes: (1) the proxy's AppRunner uses handler_cancellation=True, so a disconnect cancels the handler and its
queued request; (2) the dispatcher purges cancelled requests before deciding to swap; (3) for pool engines,
the harness waits until every copy has an empty queue, nothing in flight and no swap running before each
probe's pre- and post-idle windows (recorded as guard.waited_for_quiet_engine_s). The 5 % utilization limit
itself is unchanged. Test: tests/test_swap_proxy.py::test_abandoned_queued_request_causes_no_swap.
Rejected: relaxing the idle-utilization limit for pool cells (that is the check that catches a game).

## Task 6 (2026-11-26, owner review of the pilot): close the native-handicap and comparator-pair threats

### C41: pilot2 design
- **Native-best (group A).** max_loras ∈ {32, 64, 128} at 128 adapters and {32} at 20 adapters, Zipf 1.2 and 0.8,
  same equal_knob 12 GiB budget (more GPU adapter slots come out of the KV cache; KV tokens recorded per cell),
  max_cpu_loras 128. **native-default (max_loras 16) is the pilot's cell, not re-run**: re-running the four
  16-slot cells costs ~1.8 GPU-h that the night does not have alongside groups B-F. Night-to-night drift is
  checked instead by group D (native-n20-z1.2 at 16 slots, re-measured) and group B (native-n1, merged-n1, base
  re-measured). native-best = the max_loras with the highest goodput, including 16. Rejected: re-running 16
  (time); fewer slot values (the owner's sweep).
- **Interleaved rounds (group B).** native-n1, merged-n1 and base each run 3 times as separate cells (one engine
  launch each), in a Latin order (r1: native, merged, base; r2: merged, base, native; r3: base, native, merged),
  each with a 5-point grid at 2 % steps centred on the pilot knee (21.8 and 25.8 req/s), one repeat per round,
  a different seed per round. The goodput and its CI come from pooling all rounds' dense probes (isotonic fit,
  10 s block bootstrap; scripts/analysis/pilot2_report.py), and ratio CIs from independent bootstrap replicates.
  Interleaving spreads slow drift (thermal, page cache, desktop) across configurations. Rejected: one long cell
  per configuration (drift is confounded with configuration).
- **`dense.grid_centre`** (bench/goodput.py): skip the coarse search and centre the grid on a known knee. Used by
  groups B and D (D: 19.5 req/s, 5 points at 2.5 % steps, 3 repeats, replacing the pilot's above-grid bound).
- **Clean merged-packed (group C).** merged with 2 adapters on 2 copies (each copy holds one merged model, the
  initial load is the only reload) vs native-n2, both uniform over the 2 adapters. The swap-transient measurement
  now also forces the single initial load on a copy that owns one adapter.
- **wall_cap_min 40** on every pilot2 cell (none should need it; it bounds a surprise).
- **Swap-heavy cells are not re-run**; PILOT2 reports them as bounds set by disk and page cache on this box.
- **Night chain** (scripts/run_pilot2_night.sh): refuses outside 22:00-08:00; waits for 10 min of idle GPU
  (memory < 3 GiB, utilization <= 5 %) before the first launch; pilot2 (A-D), then the 0.29.0 smoke cell and,
  only if it completes, pilot2-v029 (group E), then the SGLang dense cell (F) if >= 75 min remain; deadline 07:45.

### C42: vLLM 0.29.0 venv toolchain
The PTX 9.5 error came from `nvidia-nvvm` 13.5.37 (cicc), with `nvidia-cuda-crt` and `nvidia-cuda-nvdisasm`
also at 13.5.37, against nvcc 13.2.78 / cuda-toolkit 13.2.1 / torch cu132. Pinned all three to 13.2.78, as in the
main venv; nvjitlink stays 13.5.37 as in the main venv. FlashInfer 0.6.18's sampling op now builds on the CPU
(ninja, sm_120f). Lockfile env/vllm-0.29.0.lock.txt regenerated. The runtime test is the first cell of group E.

### C43: guard after the 2026-11-26 15:31 trip: 768 MiB in-run margin, retries instead of stops
- **Trigger:** pilot2 cell `native-n128-z1.2-ml128`, probe `dense:9.0893:r2`, tripped the in-run memory check:
  +330 MiB over the post-warmup reference (limit 256), seen only in the 3 s post-probe idle window at 0-4 %
  utilization. Desktop memory with no engine of ours moved 2582 -> 2375 -> 2094 MiB over the same half hour.
  The chain sat stopped from 15:31 until the owner's decision.
- **Owner decision, standing rule:**
  - in-run memory margin 256 -> **768 MiB** (`GuardThresholds.margin_mib`; also the post-run residual limit);
  - a **memory-only trip** (utilization 0-5 %) marks that probe invalid, waits 60 s and retries it, up to 3 times;
    a 4th trip skips the cell (`CellSkip`, recorded as `cell_failed`) and the matrix continues; pre-launch
    calibration trips retry the same way;
  - a **utilization trip** (> 5 % while our engine is idle) waits until utilization has been <= 5 % for 60 s, then
    retries; if it is still busy after 10 min the matrix exits 3 and the chain polls until the GPU has been idle
    for 10 min, then resumes the same matrix by itself (finished cells skipped, valid probes reused). Utilization
    spikes therefore still invalidate probes;
  - a post-run memory residual is recorded but no longer stops the matrix; a post-run utilization trip waits as above.
- **Recorded per probe** (`summary.json` `guard`): `mem_growth_over_ref_mib`, `mem_change_min_mib`, `used_mib_max`,
  `mem_tripped`, `util_tripped`, `foreign_mem_prelaunch_mib`, `foreign_mem_est_max_mib` (pre-launch desktop level
  plus any growth over the reference; our engine's footprint is constant after warmup, so growth is attributed
  to the desktop). Every trip is a `guard_trip` event in the matrix events file. PILOT2.md flags valid probes whose
  growth exceeded the old 256 MiB margin.
- Tests: `tests/test_guard_retry.py`.

### C44: send-lag-only invalid probes that fail anyway count as fails; undetermined cells are reopened
- **Trigger:** pilot2 `native-n128-z0.8-ml128` (2026-11-26 19:27-19:30): the coarse probe at 12 req/s was
  invalid twice, only because 9-10 of 528 sends were > 5 ms late (6 allowed, p99 5.5 ms) at attainment
  0.14-0.16 (TTFT p99 6 s against a 1 s SLO). The search ended "undetermined", and the cell was still recorded
  `cell_done` with no goodput number. The client lags a few ms under heavy overload.
- **Rule:** the probe summary carries `attainment_ub_if_late_passed`, the attainment if every late-sent request
  had passed the SLO. A probe invalid *only* by the send-lag gate whose bound is still below target is counted as a
  fail by the coarse search: lateness cannot have caused that failure. Lagged passes stay invalid, as do lagged
  probes in the dense grid (excluded from the fit).
- A cell whose dense search did not bracket because of invalid probes now fails (non-fatal, `cell_failed`) instead
  of being done. Events gain `cell_reopen` (append-only file), and a matrix pass reopens cells recorded done before
  C44 with that status. The night chain runs pilot2.yaml a second time to pick these cells up. The z0.8-ml128 cell
  was reopened by hand at 19:35, and its valid probes (cold, closed c8/c32, coarse 8) are reused.
- Same cause, second form: `native-n128-z0.8-ml64` (19:58) bracketed 12 (pass) / 24 (fail), and its midpoint 16.97 was
  invalid twice by send lag. The old search kept the stale bracket, so the dense grid sat at 15.8-18.3 req/s, where
  every point fails. The reopen test therefore also covers any cell whose coarse status is `undetermined`. On the rerun
  the valid coarse probes are reused, 16.97 counts as a fail and the search bisects below it. The old grid's valid
  probes stay in the pool as real data above the knee.
- **Also noted** (no harness change): a cell resumed after the 15:31 trip reused the cached memory knob (0.7537), and
  the desktop held 296 MiB less, so its second launch got 22528 KV tokens against 20480 at the first.
  PILOT2.md reports that cell's crossing pooled and from the first launch only. Later ml128 launches also show
  22528.

### C45: lower-grid extension for native-n128-z0.8-ml32
The C44 rerun of `native-n128-z0.8-ml32` bracketed coarse at 13.09 (pass) / 14.27 (fail), with 12 also passing at
1.0. Its 4 × 3 grid (12.70-14.70) put the isotonic 95 % crossing below the grid: at 12.70 the attainment was
0.90 / 0.92 / 1.0. A new cell `native-n128-z0.8-ml32-low` (same engine config, fresh launch, grid centred at
12.2, 4 points at 2.5 % steps, 3 repeats) is appended to pilot2.yaml, so the chain's second pass runs it after
group D. The report pools its probes with the parent cell's. The launches differ (the KV tokens are recorded for
both), and PILOT2.md states this.

### C46: group B extension (rounds 4-6) and within-round ratios
- **Problem:** group B's grids (2 % steps around the night-1 knees, 21.8 and 25.8) were too narrow. Round 1
  (01:14-01:38) ran slow for all three configurations alike: at the lowest rates, native reached 0.32, merged 0.56
  and base 0.52 attainment. Rounds 2 and 3 matched night 1. Host CPU, steal and the per-cell GPU snapshots show no
  difference. In every pool (native, merged, base) the pooled isotonic crossing therefore falls below the lowest grid
  rate, a bound only.
- **Extension:** rounds 4-6 (seeds 104-106, rotated orders), 5 points at 3 % steps, centred at 21.2 (native,
  19.98-22.49) and 25.0 (merged and base, 23.56-26.53), 1 repeat. They are appended to pilot2.yaml and run by a third
  chain pass after group E and before group F (F still needs >= 75 min left).
- **Report:**
  - pools rounds 1-6;
  - adds a within-round ratio table: each round's three cells ran back to back, so slow drift between rounds
    cancels, which the pooled fit does not do;
  - the r2 and r3 merged ÷ native ratios were 1.13 and 1.18.
- **Note on the C43 memory flags:** all 19 flagged probes are in `merged-n2-k2`. Its growth is a constant +274-276
  MiB from the first probe to the last. That is the second copy's allocation after the post-warmup reference, our
  engine and not the desktop; the estimated desktop level stays 2398 MiB.

### C47: night run 2026-11-27 (branch nightrun-2026-11-27): drift design, NVML energy flag
- **Reference cell:** native, 20 adapters, Zipf 1.2, max_loras 16, 12 GiB equal_knob (pilot2
  `native-n20-z1.2-recentred`, 18.58 req/s). One **round** = one dense grid: 5 rates at 4 % steps centred at 18.4
  (17.01-19.90; ±8 % covers the night-2 drift), 60 s each with the first 15 s excluded, 1 repeat. That gives an
  isotonic crossing plus a block-bootstrap CI per round, as group B did.
- **Identical workload every round** (seed 0, order_seed 21). This differs from group B, which used one seed per
  round: here the question is whether the system drifts, so the workload is held fixed.
- **Regimes:**
  - (a) a fresh server per round (one cell each, with the full launch, calibration, high-water, touch and warmup);
  - (b) one long-lived server, 10 rounds back to back in one cell (new `rounds` option in bench/matrix.py: each round
    in its own subdirectory, with event keys `b:r<k>`).
- **Order a01-a04, b, a05-a08 (ABA):** a time-of-night trend shows in (a) on both sides of (b), so it cannot be
  mistaken for a server-state effect.
- **Telemetry, outside the goodput code:**
  - `scripts/nightrun/telemetry.py`, every 2 s: NVML temperature, clocks, power, energy counter, utilization,
    memory, throttle reasons and pstate; /proc/meminfo free memory and page cache; CPU busy/steal; /proc/cpuinfo
    MHz; PSI.
  - `scripts/nightrun/wincounters.ps1`, every ~17 s: per-process Windows GPU-engine utilization, host CPU %,
    CPU performance % (the actual clock against nominal) and available memory.
  - `scripts/nightrun/snapshot.sh` (matrix option `snapshot_cmd`), at every cell and round boundary, never inside a
    probe: top processes and the Windows GPU process list.
  - The report joins the telemetry to each round by time.
- **NVML energy (Goal 1b):**
  - Turned on with `bench.matrix --nvml-energy` (module flag `ENERGY`, off by default). Each open-loop and
    closed-loop probe then gets an `energy` key in its summary. Nothing in goodput reads it, and with the flag off
    the code path is unchanged (tests/test_energy.py).
  - `nvmlDeviceGetTotalEnergyConsumption` (mJ) is read once just before and once just after `run_plan`. A 50 ms
    thread integrates `nvmlDeviceGetPowerUsage` over the same window, giving a second source.
  - An idle window just before each probe gives idle power (net J/token = power integral minus idle power × window).
  - J per output token = window energy ÷ completion tokens of all successful requests in the window (warm-up
    seconds and drain included). J per request uses the same window.
- **Counter quirk found before the run** (idle, `results/nightrun-2026-11-27/nvml_counter_check_idle_1745.json`):
  - On WSL2 (driver 621.24) the counter's rate depends on how often it is read. Read twice over 15 s it gives
    17.7 W against 18.0 W from power.draw. Polled every 1 s it gives 18.0, every 0.25 s 20.2, every 50 ms 32.1, and
    every 2 ms 76.8.
  - Polled continuously, it updates every ~0.104 s.
  - So the meter never polls the counter: two reads per window. The 2 s telemetry sidecar's reads are within the
    unbiased range.
- **Energy sweep:** closed loop at concurrency 4 / 16 / 64 (64 = max_batch_size, saturated), 60 s each with 10 s
  warm, on the regime-(b) server after its rounds. This is the only GPU time added for 1b.

### C48: drift extension after Goal 2
After Goal 2 (CPU-side, GPU idle), more regime-(a) rounds (`matrices/nightrun-ext.yaml`, same cell and workload)
run until 07:00. Night 2's slow rounds came at 01:14-01:38 and around 04:00-05:00 PST, and the core ABA block ends
~00:40. Without the extension, the verdict could miss a time-of-night effect.

### C49: end of the night run; drift read on attainment and TPOT, not only on the 95 % crossing
- The extension's 30 cells finished at 05:10. No further GPU work was started: the remaining time went to the
  write-up, the red-team pass and the push before 07:30.
  - Rejected: more rounds of the same cell. The trend was already clear over 7 h.
  - Rejected: a GPU microbenchmark with no early-night baseline to compare against.
  - The one test that would discriminate needs a WSL/VM or Windows restart between rounds (`wsl --shutdown`).
    That ends this session and is the owner's call.
- **Drift metrics.** The 95 % crossing hardly moves (−0.7 %). It falls between the 18.40 and 19.14 grid points,
  where attainment at 18.40 stays ≥ 0.98. So the verdict is also read on:
  - attainment at 19.14 (first quarter of the regime-(a) rounds against the last: 0.82 → 0.56);
  - TPOT p50 at 17.01 (20.9 → 21.8 ms);
  - TTFT p50 at 18.40.
  These were all recorded per round from the start. Only the reading is added, and nothing in the goodput code
  changed.

### C50: sidecar off/on/off test of NVML counter read bias under load
- **Why.** The red team found that the 2 s telemetry sidecar reads `nvmlDeviceGetTotalEnergyConsumption` in every
  probe window. Two further observations make that a problem for the counter figures:
  - at idle, 1 s polling already reads +2-8 % over the unpolled counter;
  - the meter's counter ÷ power-integral ratio drifts 0.952 → 0.938 over the night.
  So the meter's two-read counter J may carry a sidecar-read bias.
- **Test.** Three fresh-server rounds of the reference cell (y01, y02, y03), ~05:22-05:50, inside the window and
  before the 07:00 GPU cutoff:
  - y01 and y03: telemetry sidecar and Windows counters off;
  - y02: the 2 s sidecar on.
  - Compare the counter ÷ power-integral ratio per probe.
- **Cost:** ~25 GPU-min. The goodput code is unchanged.

### C51: the speed-up at 05:30-05:46, and six more rounds
- **Result of C50.** The counter ÷ power ratio did not follow the sidecar: y01 (off) 0.941, y02 (on) 0.982,
  y03 (off) 1.007. In the same 25 min the system got much faster, with no change on our side:
  - TPOT p50 at 17.01: 21.67 → 18.37 → 18.16 ms;
  - goodput 18.48 → 19.24 → ≥ 19.90 (the top of the grid);
  - engine CPU 1.032 → 1.095 cores.
  The energy-ratio change and the speed change move together. Any sidecar effect is ≤ ~1 %: y02 sits within 0.01
  of the y01/y03 midpoint.
- **Follow-up.** Rounds z01-z06 (`matrices/nightrun-post.yaml`), 05:50-06:45, deadline 06:52, before the 07:00 GPU
  cutoff:
  - with the 2 s sidecar and the Windows counters on (`telemetry_post.jsonl`, `wincounters_post.jsonl`);
  - to see whether the fast state holds, and what host variable changed with it.
  - The workload is unchanged, so the grid may now sit below the knee (above_grid bound). That is accepted: TPOT and
    attainment carry the signal.

### C52: the guest clock ran 5-6 % fast all night; recentred rounds with a correct clock
- **Finding.** The WSL2 guest clock (clocksource `tsc`) ran fast against the host all night, and the wall clock was
  stepped back about every 30 s. The 2 s telemetry timestamps show it:
  - steps of about −1.5 to −2.2 s per 30 s;
  - guest fast by 5.04 % (22:00), 5.20 %, 5.42 %, 5.87 %, 6.03 %, 6.15 % (04:00-05:10).
  - The NVML counter ÷ power-integral ratio is an independent clock check, because the counter is integrated on
    the GPU and the power integral uses guest `time.monotonic`. It says the same: 0.952 at a01 (5.0 %), 0.938 at
    x30 (6.6 %).
  - After Windows' NTP sync at 05:32:02 the steps shrank to −0.6 s per 30 s (y02, ratio 0.982), then stopped:
    no steps after 05:48, and y03 ratio 1.007.
  - At 05:56, guest `time.monotonic` agrees with the Windows clock to 0.003 % over 150 s.
- **Effect.** `time.monotonic` paces the open-loop sends and times every latency. With the clock x % fast:
  - the real offered rate is x % above nominal;
  - every latency is measured x % long, so the SLOs are effectively x % tighter.
  The night's slow "drift" is the growth of x from 5.0 % to 6.2 %, and the 05:32 speed-up is x going to 0.
- **Rounds w01-w05** (`matrices/nightrun-post2.yaml`), same cell and workload. The grid is recentred at 19.6
  (18.12-21.20) because the old grid tops out at 19.90 and y03 already passed it. They give a crossing in real
  time.
  - z01 is kept (old grid, correct clock), and z02 is interrupted at the switch. Partial files are kept.
- **Not corrected in place.** No earlier result file is changed. NIGHTRUN.md gives a first-order clock-corrected
  view: real rate = nominal × (1 + x).
- **Correction (06:45, second red-team pass).** The per-hour step estimates above came from a script with the wrong
  denominator, which understated x by about x². Fixed values: guest fast by 5.62 % (22:00) → 7.02 % (05:00) from the
  steps, and 5.17 → 6.65 % from the NVML ratio. Clock-corrected goodput is 19.65-19.76 by hour; the w01-w05 rounds
  with a correct clock measured 19.69-19.73. The case that monotonic itself ran fast during the night rests on the
  NVML ratio plus the post-fix check (NIGHTRUN.md, Verdict caveats).
