# Pilot 2: do the baseline spreads survive a tuned native vLLM? (Task 6)

**Nothing here is a paper number.** The stage-0 debug box is an RTX 5080 16 GB under WSL2, shared with a Windows
desktop.
- **GPU work:** 2026-11-26 15:09 → 2026-11-27 07:02 PST, with owner pauses at 15:31–19:10, 21:39–23:53 (including
  a 22:50 owner session) and the C43 guard pauses.
- **Tables:** from `scripts/analysis/pilot2_report.py`; the full output is at the end.
- **Harness decisions made during the run:** C43–C46 in docs/DECISIONS.md.

The pilot (PILOT.md, night 1, max_loras 16) is "native-default". Tonight's runs are "night 2".

## Verdict: **GO, on a narrowed claim**

The review raised two threats. Both are now closed.

1. **Native was handicapped by its adapter-slot setting, and fixing that shrinks but does not remove the gaps.**
   - At 128 adapters, raising max_loras from 16 to 32 or 64 lifts native goodput by **1.21× [1.16–1.26]** (Zipf
     1.2, best 32 slots) and **1.41× [1.31–1.46]** (Zipf 0.8, best 64 slots).
   - At 20 adapters it changes nothing (1.00×; 32 slots are slightly worse than 16).
   - 128 slots are worse than 64 everywhere, because the slots eat KV cache (20–22 k tokens left, against 69 k at 16
     slots).
   - With native-best, bare base ÷ native falls from 1.88–2.51× to **1.54–1.78×** at 128 adapters (night-2 base). With
     night 1's base it is 1.68–1.93×.
2. **The comparator pairs are now explicit.** The claim rests only on the pairs in the table below. Bare base serves
   no adapter, so it is a LoRA-free ceiling, not a competing way to serve the adapters.

### The claim the data supports (stage 0, to be re-measured on the paper box)

> On one 16 GB GPU at a 12 GiB equal-knob budget (Qwen3-1.7B, rank-16 adapters, 512-in / 128-out, TTFT 1 s /
> TPOT 50 ms at 95 %):
>
> **(a)** Which configuration a paper calls "the vLLM baseline" moves the measured goodput by **1.5–1.9× at 128
> adapters** even after native multi-LoRA is tuned. That pair is the bare base model vs native-best, and the lower
> CI bounds are 1.52 and 1.75 with the night-2 base reference. It moves goodput by 1.3–1.4× at 20 adapters (Zipf
> 0.8; borderline at Zipf 1.2) and by 1.13–1.23× at 1 adapter.
>
> **(b)** Native's own adapter-slot setting (max_loras, default 16 in this harness) is by itself a ≥ 1.3× choice at
> 128 adapters with Zipf 0.8 (1.41× [1.31–1.46]).
>
> **(c)** Among configurations that actually serve every adapter's output without reloading weights during the run,
> the spread stays **below 1.3×**. Merged-packed beats native by 1.13–1.20× per round at 1 adapter. At 2 adapters
> on 2 merged copies, native wins: merged reaches at most 0.79× of native, because the two copies split the budget.
>
> Configurations that reload weights during the run (model swap; merged copies with more adapters than copies) are
> at least 35–100× slower than native on this box. That is bounded by disk and page cache here, so it is reported as bounds, not ratios.

**This does not support** a claim that merged-packed or swap baselines differ from native by ≥ 1.3× without
reloads. They don't (pair (c)). Nor does it support quoting the pilot's 2.73× as a baseline-choice effect: part of
it was native's slot setting, which is pair (b).

### Pairs, with native-default and native-best

Goodput is in req/s at 95 % attainment, with [95 % CI]. "<" or "≥" means the crossing lies outside the grid, so the
value is a bound.

| pair | serves the adapters? | n | Zipf | with native-default | with native-best | ≥ 1.3× with native-best? |
|---|---|---|---|---|---|---|
| merged (1 copy) ÷ native | both | 1 | — | per round 1.13–1.20× (pooled 1.19× [1.17–1.22], native side a below-grid bound) | same (1 adapter) | **no** (every round's CI upper bound ≤ 1.25) |
| merged (2 copies, no reloads) ÷ native | both | 2 | — | ≤ 0.79× (native ≥ 1.26× merged) | same | no |
| base ÷ native | base serves none | 1 | — | 1.19× [1.17–1.22] | same | no |
| base ÷ native | base serves none | 20 | 1.2 | 1.28× [1.27–1.31] | 1.28× (16 slots stay best) | borderline (1.39× with night-1 base) |
| base ÷ native | base serves none | 20 | 0.8 | 1.33× [1.30–1.38] | 1.33× (16 slots stay best) | **yes** (1.44× with night-1 base) |
| base ÷ native | base serves none | 128 | 1.2 | 1.88× [1.80–1.96] | **1.54× [1.52–1.60]** (32 slots) | **yes** (1.68× with night-1 base) |
| base ÷ native | base serves none | 128 | 0.8 | 2.51× [2.36–2.63] | **1.78× [1.75–1.85]** (64 slots) | **yes** (1.93× with night-1 base) |
| native-best ÷ native-default | both (same engine) | 128 | 1.2 | — | 1.21× [1.16–1.26] | no |
| native-best ÷ native-default | both (same engine) | 128 | 0.8 | — | **1.41× [1.31–1.46]** | **yes** |
| native-best ÷ native-default | both (same engine) | 20 | 1.2 / 0.8 | — | 1.00× / 1.00× | no |
| swap, merged with reloads | both | 20, 128 | both | bounds only: < 0.125–0.5 req/s, native ÷ these ≥ 35.7–101× (PILOT.md) | not re-run | not a ratio (disk / page-cache bound here) |

How to read the base columns:
- "base" is group B's 6 rounds pooled (night 2, 23.73 [23.57–24.43]).
- The "with night-1 base" values use the pilot's base, 25.77 [25.34–25.88].
- The two brackets the drift described in the caveats.

## Native-default vs native-best vs merged vs base, per adapter count

| n | Zipf | native-default (16 slots) | native-best (slots) | merged, no reloads | base |
|---|---|---|---|---|---|
| 1 | — | night 1: 21.78 [21.72–21.98]; night 2 per round: 20.45–21.97 | = default | night 1: 25.76; night 2 per round: 24.51–25.49 | night 1: 25.77; night 2 pooled 23.73 [23.57–24.43] |
| 2 | — | 20.74 [20.23–20.79] | = default | < 16.47 (2 copies) | as n = 1 |
| 20 | 1.2 | 18.58 [18.56–18.63] (re-centred; night 1 ≥ 19.07) | 18.58 (16) | reloads: < 0.5 (PILOT.md) | as n = 1 |
| 20 | 0.8 | 17.87 [17.55–18.23] | 17.87 (16) | reloads: failed (PILOT.md) | as n = 1 |
| 128 | 1.2 | 12.66 [12.25–13.21] | 15.36 [15.04–15.62] (32) | reloads: < 0.125 (PILOT.md) | as n = 1 |
| 128 | 0.8 | 9.45 [9.16–10.02] | 13.36 [13.01–13.52] (64) | reloads: < 0.25 (PILOT.md) | as n = 1 |

### max_loras sweep (group A): native goodput and KV cache, same 12 GiB knob

| n | Zipf | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|
| 20 | 1.2 | 18.58 (68 608 KV) | 17.52 (62 976) | — | — |
| 20 | 0.8 | 17.87 (68 608) | 17.33 (62 976) | — | — |
| 128 | 1.2 | 12.66 (68 608) | **15.36** (62 976) | 14.69 (50 688) | 9.86 (20 480 / 22 528) |
| 128 | 0.8 | 9.45 (68 608) | 12.69 (62 976) | **13.36** (50 688) | 9.60 (22 528) |

- With 128 adapters, 16 slots page adapters constantly, while 128 slots leave too little KV. The optimum is 32–64.
- With 20 adapters, the 16 slots already hold the hot set, and 32 only costs KV.
- max_cpu_loras was 128 in every cell, at least the adapter count.

## Group B: n = 1, six interleaved rounds

| round (night 2, PST) | native | merged | base | merged ÷ native | base ÷ native |
|---|---|---|---|---|---|
| r1 (01:14–01:38) | < 20.95 | < 24.80 | < 24.80 | (bounds) | (bounds) |
| r2 (01:38–02:02) | 21.97 [21.88–22.27] | 24.85 [24.81–26.31] | 24.86 [24.81–26.30] | 1.13× [1.12–1.19] | 1.13× [1.12–1.19] |
| r3 (02:02–02:25) | 21.54 [21.43–21.82] | 25.49 [25.37–25.81] | 25.60 [25.40–25.83] | 1.18× [1.17–1.20] | 1.19× [1.17–1.20] |
| r4 (04:47–05:12) | 20.80 [20.65–21.38] | 25.07 [24.77–25.29] | 25.06 [24.72–25.30] | 1.20× [1.17–1.22] | 1.20× [1.17–1.22] |
| r5 (05:12–05:36) | 20.45 [20.14–21.01] | 24.51 [24.35–25.04] | 25.08 [25.06–25.11] | 1.20× [1.17–1.24] | 1.23× [1.19–1.25] |
| r6 (05:36–06:00) | < 19.98 | < 23.56 | < 23.56 | (bounds) | (bounds) |

- The four rounds whose crossings lie inside the grid give merged ÷ native = 1.13–1.20×.
- Night 1 gave 1.18× [1.16–1.19]. The 1.18× is therefore a stable ~1.13–1.20× effect, below 1.3×.
- Merged (one merged checkpoint) and bare base agree within 3 % in every round. Merging the adapter costs nothing
  measurable; the native LoRA path costs ~15–20 % at 1 adapter.
- Rounds 1–3 use 2 % grids centred on night 1's knees. Rounds 4–6 (C46) use 3 % grids set lower.

## Group C: merged-packed with no reloads (2 adapters, 2 copies)

- **merged-n2-k2:** each copy holds one merged checkpoint, with 0 reloads in every probe. Its 95 % crossing lies
  below its grid (< 16.47 req/s).
- **native-n2:** 20.74 [20.23–20.79].
- **Why merged loses:** the two copies share the 12 GiB budget, so each has about half the KV cache of the single
  native engine.
- **What this shows:** merged-packed has to hold one copy per hot adapter, so it loses to native as soon as more
  than one adapter is in use, even with no reloads at all.

## Group E: vLLM version sensitivity (0.29.0 vs 0.34.0, native, 16 slots)

vLLM 0.29.0 now runs on this box. Its smoke cell passed: a valid probe at 4 req/s, and c32 at 14.72 req/s.

| cell | 0.29.0 | 0.34.0 | ratio |
|---|---|---|---|
| native, n = 1 | ≥ 20.79 (above grid); c32 17.28 | 21.78 (night 1); c32 17.92 | ≥ 0.95× goodput, 0.96× c32 |
| native, n = 20, Zipf 1.2 | 18.24 [18.16–18.36]; c32 14.72 | 18.58 [18.56–18.63] (night 2, re-centred); c32 15.36 (night 1) | 0.98× goodput, 0.96× c32 |

Two releases apart, the native path is within 2–5 %. Version choice is not a meaningful spread source here.
0.9.0.1 still does not run (PILOT.md).

## Group F: SGLang dense cell

- **SGLang 0.5.23, `sglang-dense-z1.2`** (stage0b-dense, equal_kv arm, 30 720 KV tokens): **14.05 req/s [13.79–14.22]**.
- **vLLM 0.34.0** in the same matrix: 13.21 [13.01–13.55] (STAGE0B). SGLang ÷ vLLM = **1.06×**, below 1.3×.
- **Mixed conditions:** the cell resumed a 2026-11-25 run. It reused 10 dense and 6 coarse probes from that night
  (adapters not pre-touched) and added 5 dense probes tonight (pre-touched, C22). The two nights are pooled in one
  fit. That mix is recorded, not corrected. The engine choice is not a spread source here either.

## Caveats

- **Drift.**
  - Over the night, the same configuration got up to ~8 % slower: base went from 25.6 req/s (r3) to below 23.6 (r6),
    and night 1 measured 25.77.
  - Round 1 was also slow, which rules out simple monotone heating.
  - Host CPU, steal and the GPU state at each cell start show no difference. The cause is unknown.
  - Ratios within a round are stable (1.13–1.23×). The base ÷ native-best pairs combine a night-2 base with native
    cells measured hours apart, so both base references are shown.
  - Drift cannot remove the 128-adapter spreads: even the lower bracket is ≥ 1.52.
- **Resumed cells.**
  - `native-n128-z1.2-ml128` was cut by the 15:31 guard trip. It finished on a second launch with 22 528 KV tokens,
    against 20 480 on the first (the desktop held 296 MiB less).
  - Pooled it gives 9.86; from the first launch only it gives 9.64 [9.42–10.02]. Neither is native-best.
  - Three Zipf-0.8 cells were reopened under C44. A pre-C44 search had ended undetermined: probes invalid only by
    late sends while overloaded, at 0.08–0.30 attainment.
  - `native-n128-z0.8-ml32` was completed by a lower-grid extension cell on a fresh launch (C45).
- **Memory.**
  - Every vLLM 0.34.0 cell ran at the same knob (gpu_memory_utilization 0.7537). That is the equal_knob arm by
    design, and the KV tokens are recorded per cell.
  - The measured loaded peaks tonight were 11.8–12.4 GiB against the 12 GiB target, because the desktop's level
    differed from the knob's calibration.
  - The 0.29.0 cells reused the same knob and peaked at 12.63 GiB.
- **Guard (C43).**
  - Only three trips mattered: the 15:31 memory-only trip (+330 MiB at 0 % utilization), one 6 % utilization blip
    (retried), and the owner's 22:50 session (5 GiB, 40–70 %), during which no engine was launched.
  - Every valid probe whose memory grew > 256 MiB is in `merged-n2-k2`. That growth is a constant +274 MiB from its
    first probe on, our second copy's allocation, not desktop load.
- **Swap-heavy cells were not re-run** (owner instruction). Their numbers are night 1's bounds. Reload-bound
  throughput on this box is set by disk and page cache (WSL2 ext4 VHD, ~3.4 GB per merged checkpoint), not by the
  serving method, so these are not ratios.

## What happened (night 2)

| PST | event |
|---|---|
| 15:00 / 15:09 | chain armed for the owner's 15:00 start; GPU idle 10 min, group A starts |
| 15:31 | memory-only guard trip (+330 MiB at 0–4 % in a post-probe idle window); chain stopped and reported |
| 19:01 / 19:10 | C43 guard rules (768 MiB margin, retries, auto-resume); chain restarted |
| 19:30–20:27 | C44: three Zipf-0.8 cells ended undetermined on send-lag-only invalid probes; fixed, reopened |
| 21:39 | owner needs the GPU: running cell stopped with SIGINT (valid probes kept), GPU released |
| 22:48–23:00 | resume; owner's session (5 GiB, 40–70 %) trips the pre-launch utilization check; chain pauses and polls |
| 23:53 | GPU idle 10 min; chain resumes |
| 00:56 | C45: lower-grid extension for native-n128-z0.8-ml32 |
| 01:14–03:35 | groups B (r1–r3), C, D |
| 03:41 | C46: group B rounds 4–6 added (pooled crossings had fallen below the grids) |
| 03:52–04:47 | group E: 0.29.0 smoke runs; native n = 1 and n = 20 on 0.29.0 |
| 04:47–06:00 | group B rounds 4–6 |
| 06:00–07:02 | group F (SGLang dense cell); chain done 07:02, no engine left on the GPU |

## Full report output

Generated 2026-11-27 07:05 PST by `.venv-bench/bin/python scripts/analysis/pilot2_report.py`.

## Native-default vs native-best vs merged vs base, per adapter count

Goodput, req/s at 95 % attainment, [95 % CI]. native-default = max_loras 16 (pilot, 2026-11-26 night 1).

| n | Zipf | max_loras | native goodput | KV tokens | c8 req/s | c32 req/s | source |
|---|---|---|---|---|---|---|---|
| 20 | 1.2 | 16 | ≥ 19.07 [18.94–19.07] | 68608 | 6.88 | 15.36 | `native-n20-z1.2` (pilot) |
| 20 | 1.2 | 16 | 18.58 [18.56–18.63] | 68608 | — | — | `native-n20-z1.2-recentred` (pilot2) |
| 20 | 1.2 | 32 | 17.52 [17.36–18.16] | 62976 | 6.24 | 14.08 | `native-n20-z1.2-ml32` (pilot2) |
| 20 | 0.8 | 16 | 17.87 [17.55–18.23] | 68608 | 6.72 | 14.72 | `native-n20-z0.8` (pilot) |
| 20 | 0.8 | 32 | 17.33 [16.93–17.43] | 62976 | 6.24 | 13.82 | `native-n20-z0.8-ml32` (pilot2) |
| 128 | 1.2 | 16 | 12.66 [12.25–13.21] | 68608 | 6.56 | 13.1 | `native-n128-z1.2` (pilot) |
| 128 | 1.2 | 32 | 15.36 [15.04–15.62] | 62976 | 6.08 | 12.8 | `native-n128-z1.2-ml32` (pilot2) |
| 128 | 1.2 | 64 | 14.69 [14.60–14.97] | 50688 | 5.6 | 12.46 | `native-n128-z1.2-ml64` (pilot2) |
| 128 | 1.2 | 128 | 9.86 [9.43–10.02] | 20480 / 22528 | 4.96 | 10.9 | `native-n128-z1.2-ml128` (pilot2) |
| 128 | 0.8 | 16 | 9.45 [9.16–10.02] | 68608 | 6.24 | 10.6 | `native-n128-z0.8` (pilot) |
| 128 | 0.8 | 32 | 12.69 [12.60–12.84] | 62976 | 5.76 | 11.52 | `native-n128-z0.8-ml32` (pilot2) |
| 128 | 0.8 | 64 | 13.36 [13.01–13.52] | 50688 | 5.6 | 10.88 | `native-n128-z0.8-ml64` (pilot2) |
| 128 | 0.8 | 128 | 9.60 [9.23–10.02] | 22528 | 4.8 | 10.1 | `native-n128-z0.8-ml128` (pilot2) |

native-n128-z1.2-ml128 from its first launch only (20480 KV tokens, probes before the 15:31 trip): 9.64 [9.42–10.02].

#### Summary per adapter count

| n | Zipf | native-default | native-best (max_loras) | merged (no reloads) | base | base ÷ native-default | base ÷ native-best | merged ÷ native-best |
|---|---|---|---|---|---|---|---|---|
| 1 | — | < 19.98 [19.99–20.31] | = default (1 adapter) | 23.75 [23.59–24.45] (1 copy) | 23.73 [23.57–24.43] | 1.19× [1.17–1.22] (bound involved) | 1.19× [1.17–1.22] (bound involved) | 1.19× [1.17–1.22] (bound involved) |
| 2 | — | 20.74 [20.23–20.79] | = default (2 adapters) | < 16.47 [16.47–16.67] (2 copies) | 23.73 [23.57–24.43] | 1.14× [1.14–1.19] | 1.14× [1.14–1.19] | 0.79× [0.79–0.82] (bound involved) |
| 20 | 1.2 | 18.58 [18.56–18.63] | 18.58 [18.56–18.63] (16) | reloads: bound only (PILOT.md) | 23.73 [23.57–24.43] | 1.28× [1.27–1.31] | 1.28× [1.27–1.31] | — |
| 20 | 0.8 | 17.87 [17.55–18.23] | 17.87 [17.55–18.23] (16) | reloads: bound only (PILOT.md) | 23.73 [23.57–24.43] | 1.33× [1.30–1.38] | 1.33× [1.30–1.38] | — |
| 128 | 1.2 | 12.66 [12.25–13.21] | 15.36 [15.04–15.62] (32) | reloads: bound only (PILOT.md) | 23.73 [23.57–24.43] | 1.88× [1.80–1.96] | 1.54× [1.52–1.60] | — |
| 128 | 0.8 | 9.45 [9.16–10.02] | 13.36 [13.01–13.52] (64) | reloads: bound only (PILOT.md) | 23.73 [23.57–24.43] | 2.51× [2.36–2.63] | 1.78× [1.75–1.85] | — |

base = group B pooled (rounds 1-6) where available, else the pilot's base cell; the n = 1 row is night 2. Bare base serves no adapter.

#### n = 1, pilot (night 1) vs group B (interleaved rounds, night 2)

| configuration | night 1 (pilot, 4 rates × 3) | night 2 (pooled rounds) | rates night 2 |
|---|---|---|---|
| native | 21.78 [21.72–21.98] | < 19.98 [19.99–20.31] | 19.983, 20.5825, 20.9535, 21.2, 21.3725, 21.8, 21.836, 22.236, 22.4911, 22.6807 |
| merged | 25.76 [25.36–25.87] | 23.75 [23.59–24.45] | 23.5649, 24.2718, 24.7982, 25, 25.2941, 25.75, 25.8, 26.316, 26.5225, 26.8423 |
| base | 25.77 [25.34–25.88] | 23.73 [23.57–24.43] | 23.5649, 24.2718, 24.7982, 25, 25.2941, 25.75, 25.8, 26.316, 26.5225, 26.8423 |

merged ÷ native at n = 1: night 1 1.18× [1.16–1.19]; night 2 1.19× [1.17–1.22] (bound involved).
base ÷ merged at n = 1 (night 2): 1.00× [0.97–1.03].

Per round (night 2): native r1: < 20.95; merged r1: < 24.80 [24.80–24.80]; base r1: < 24.80; native r2: 21.97 [21.88–22.27]; merged r2: 24.85 [24.81–26.31]; base r2: 24.86 [24.81–26.30]; native r3: 21.54 [21.43–21.82]; merged r3: 25.49 [25.37–25.81]; base r3: 25.60 [25.40–25.83]; native r4: 20.80 [20.65–21.38]; merged r4: 25.07 [24.77–25.29]; base r4: 25.06 [24.72–25.30]; native r5: 20.45 [20.14–21.01]; merged r5: 24.51 [24.35–25.04]; base r5: 25.08 [25.06–25.11]; native r6: < 19.98 [19.98–20.59]; merged r6: < 23.56 [23.62–24.34]; base r6: < 23.56 [23.62–24.34]

Within-round ratios (night 2; each round's three cells ran back to back):

| round | native | merged | base | merged ÷ native | base ÷ native |
|---|---|---|---|---|---|
| r1 | < 20.95 | < 24.80 [24.80–24.80] | < 24.80 | 1.18× (bound involved) | 1.18× (bound involved) |
| r2 | 21.97 [21.88–22.27] | 24.85 [24.81–26.31] | 24.86 [24.81–26.30] | 1.13× [1.12–1.19] | 1.13× [1.12–1.19] |
| r3 | 21.54 [21.43–21.82] | 25.49 [25.37–25.81] | 25.60 [25.40–25.83] | 1.18× [1.17–1.20] | 1.19× [1.17–1.20] |
| r4 | 20.80 [20.65–21.38] | 25.07 [24.77–25.29] | 25.06 [24.72–25.30] | 1.20× [1.17–1.22] | 1.20× [1.17–1.22] |
| r5 | 20.45 [20.14–21.01] | 24.51 [24.35–25.04] | 25.08 [25.06–25.11] | 1.20× [1.17–1.24] | 1.23× [1.19–1.25] |
| r6 | < 19.98 [19.98–20.59] | < 23.56 [23.62–24.34] | < 23.56 [23.62–24.34] | 1.18× [1.17–1.22] (bound involved) | 1.18× [1.17–1.22] (bound involved) |

#### Spreads after native-best

| comparison | n | Zipf | with native-default | with native-best | ≥ 1.3× with native-best? |
|---|---|---|---|---|---|
| merged ÷ native (adapter-serving, no reloads) | 1 | — | 1.19× [1.17–1.22] (bound involved) | 1.19× [1.17–1.22] (bound involved) | no |
| merged ÷ native (adapter-serving, no reloads, 2 copies) | 2 | — | 0.79× [0.79–0.82] (bound involved) | 0.79× [0.79–0.82] (bound involved) | no |
| base ÷ native (base serves no adapter) | 1 | — | 1.19× [1.17–1.22] (bound involved) | 1.19× [1.17–1.22] (bound involved) | no |
| base ÷ native (base serves no adapter) | 20 | 1.2 | 1.28× [1.27–1.31] | 1.28× [1.27–1.31] | no |
| base ÷ native (base serves no adapter) | 20 | 0.8 | 1.33× [1.30–1.38] | 1.33× [1.30–1.38] | yes |
| base ÷ native (base serves no adapter) | 128 | 1.2 | 1.88× [1.80–1.96] | 1.54× [1.52–1.60] | yes |
| base ÷ native (base serves no adapter) | 128 | 0.8 | 2.51× [2.36–2.63] | 1.78× [1.75–1.85] | yes |
| native-best ÷ native-default (max_loras only) | 20 | 1.2 | 1.00× [1.00–1.00] | 1.00× [1.00–1.00] | no |
| native-best ÷ native-default (max_loras only) | 20 | 0.8 | 1.00× [0.97–1.03] | 1.00× [0.97–1.03] | no |
| native-best ÷ native-default (max_loras only) | 128 | 1.2 | 1.21× [1.16–1.26] | 1.21× [1.16–1.26] | no |
| native-best ÷ native-default (max_loras only) | 128 | 0.8 | 1.41× [1.31–1.46] | 1.41× [1.31–1.46] | yes |

In the native-best ÷ native-default rows, both columns show the same ratio (best over default).

Drift bracket for base ÷ native-best (base reference from night 1 vs night 2):

| n | Zipf | native-best | base night 1 ÷ native-best | base night 2 ÷ native-best |
|---|---|---|---|---|
| 20 | 1.2 | 18.58 [18.56–18.63] | 1.39× [1.36–1.39] | 1.28× [1.27–1.31] |
| 20 | 0.8 | 17.87 [17.55–18.23] | 1.44× [1.41–1.47] | 1.33× [1.30–1.38] |
| 128 | 1.2 | 15.36 [15.04–15.62] | 1.68× [1.64–1.72] | 1.54× [1.52–1.60] |
| 128 | 0.8 | 13.36 [13.01–13.52] | 1.93× [1.89–1.98] | 1.78× [1.75–1.85] |

#### Version sensitivity (group E: vLLM 0.29.0 vs 0.34.0, native, max_loras 16)

0.29.0 smoke cell: done.

| cell | 0.29.0 goodput | 0.34.0 goodput (pilot) | 0.29 ÷ 0.34 | 0.29 c32 req/s | 0.34 c32 req/s |
|---|---|---|---|---|---|
| v029-native-n1 (done) | ≥ 20.79 [20.79–20.79] | 21.78 [21.72–21.98] | 0.95× [0.95–0.96] (bound involved) | 17.28 | 17.92 |
| v029-native-n20-z1.2 (done) | 18.24 [18.16–18.36] | ≥ 19.07 [18.94–19.07] | 0.96× [0.95–0.96] (bound involved) | 14.72 | 15.36 |

#### Group F: SGLang dense cell (stage0b-dense, equal_kv arm): done

goodput 14.05302433185747 req/s, CI [13.787923923480674, 14.219092840781128], status ok

#### Valid probes with desktop memory growth above the old 256 MiB margin (C43)

| cell | probe | growth over reference, MiB | est. foreign memory, MiB |
|---|---|---|---|
| merged-n2-k2 | closed:c32 | 274 | None |
| merged-n2-k2 | coarse:8.0000 | 274 | 2398 |
| merged-n2-k2 | coarse:12.0000 | 274 | 2398 |
| merged-n2-k2 | coarse:24.0000 | 274 | 2398 |
| merged-n2-k2 | coarse:16.9706 | 274 | 2398 |
| merged-n2-k2 | coarse:20.1815 | 274 | 2398 |
| merged-n2-k2 | coarse:18.5065 | 274 | 2398 |
| merged-n2-k2 | dense:18.1596:r0 | 274 | 2398 |
| merged-n2-k2 | dense:17.2948:r1 | 274 | 2398 |
| merged-n2-k2 | dense:16.4713:r0 | 274 | 2398 |
| merged-n2-k2 | dense:18.1596:r1 | 274 | 2398 |
| merged-n2-k2 | dense:18.1596:r2 | 274 | 2398 |
| merged-n2-k2 | dense:16.4713:r1 | 274 | 2398 |
| merged-n2-k2 | dense:17.2948:r0 | 274 | 2398 |
| merged-n2-k2 | dense:19.0675:r0 | 274 | 2398 |
| merged-n2-k2 | dense:17.2948:r2 | 274 | 2398 |
| merged-n2-k2 | dense:19.0675:r2 | 276 | 2400 |
| merged-n2-k2 | dense:16.4713:r2 | 276 | 2400 |
| merged-n2-k2 | dense:19.0675:r1 | 276 | 2400 |

19 flagged valid probes in total.

#### Cell status (night 2)

- pilot2 / native-n128-z1.2-ml128: done
- pilot2 / native-n128-z0.8-ml128: done
- pilot2 / native-n128-z1.2-ml64: done
- pilot2 / native-n128-z0.8-ml64: done
- pilot2 / native-n128-z1.2-ml32: done
- pilot2 / native-n128-z0.8-ml32: done
- pilot2 / native-n20-z1.2-ml32: done
- pilot2 / native-n20-z0.8-ml32: done
- pilot2 / native-n1-r1: done
- pilot2 / merged-n1-r1: done
- pilot2 / base-r1: done
- pilot2 / merged-n1-r2: done
- pilot2 / base-r2: done
- pilot2 / native-n1-r2: done
- pilot2 / base-r3: done
- pilot2 / native-n1-r3: done
- pilot2 / merged-n1-r3: done
- pilot2 / native-n2: done
- pilot2 / merged-n2-k2: done
- pilot2 / native-n20-z1.2-recentred: done
- pilot2 / native-n128-z0.8-ml32-low: done
- pilot2 / base-r4: done
- pilot2 / native-n1-r4: done
- pilot2 / merged-n1-r4: done
- pilot2 / native-n1-r5: done
- pilot2 / merged-n1-r5: done
- pilot2 / base-r5: done
- pilot2 / merged-n1-r6: done
- pilot2 / base-r6: done
- pilot2 / native-n1-r6: done
- pilot2-v029 / v029-native-n1: done
- pilot2-v029 / v029-native-n20-z1.2: done

