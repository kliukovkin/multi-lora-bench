# Pilot: how much does the choice of "vLLM baseline" change the result? (Task 5)

**Nothing here is a paper number.** Stage-0 debug box: RTX 5080 16 GB under WSL2, shared with a Windows desktop.
GPU work ran 00:37–07:49 PST on 2026-11-26 (last engine launch 07:33). Tables come from `scripts/analysis/pilot_report.py`. Methodology
changes made during the night are C35–C40 in docs/DECISIONS.md, for the owner to review.

## Verdict: **GO** (review, Task 6: GO in principle, two threats open)

> **Review, 2026-11-26.**
> 1. **Native may be handicapped.** It ran with max_loras = 16 at 20 and 128 adapters, so the 1.28–2.73×
>    base ÷ native gaps mix the native path's cost with adapter-slot paging (the CLIMB residency effect).
> 2. **Bare base serves no adapter.** The claim must rest on explicitly stated comparator pairs.
>
> See "Pairwise table restricted to configurations that serve the adapters" below, and PILOT2.md.
> The numbers in this file are unchanged.

The spread between configurations is ≥ 1.3× on many workloads, and this holds in all three ways the owner asked
to count it:

| spread counted over | GO? | comparisons ≥ 1.3× | largest |
|---|---|---|---|
| all configurations | **MET** | 11 of 15 | ≥ 206× (goodput, n = 128, Zipf 1.2: base vs merged) |
| without model swap | **MET** | 11 of 15 | ≥ 206× (same; merged with 2 copies over 128 adapters reloads constantly) |
| **without any cell that reloads weights during the run** | **MET** | **10 of 14** | **2.73× (goodput, n = 128, Zipf 0.8: bare base vs native)** |

The third row decides GO, because it contains no swapping at all. Its comparisons are native multi-LoRA vs the
bare base model at 1, 20 and 128 adapters, plus one merged copy vs native at 1 adapter.

- **Native vs bare base** ("vLLM" in Punica-style comparisons is the bare base model):

  | adapters | Zipf | goodput, req/s (native → base) | base ÷ native |
  |---|---|---|---|
  | 1 | — | 21.78 → 25.77 | 1.18× |
  | 20 | 1.2 | 19.07–20.18 → 25.77 | 1.28–1.35× |
  | 20 | 0.8 | 17.87 → 25.77 | 1.44× |
  | 128 | 1.2 | 12.66 → 25.77 | 2.04× |
  | 128 | 0.8 | 9.45 → 25.77 | 2.73× |

  - **Concurrency 32:** closed-loop throughput gives 1.15×, 1.35×, 1.40×, 1.58× and 1.95× on the same five rows.
  - **Bracket at 20 adapters, Zipf 1.2:** native's dense crossing lies above its grid, so it is a lower bound (≥ 19.07). The coarse search failed at 20.18.
  - **What it means:** a paper that calls the bare base model "vLLM" overstates its baseline by 1.2× at 1 adapter and by 2–2.7× at 128.
- **Merged vs native at 1 adapter** (one merged copy, no reloads): 25.76 vs 21.78 req/s, **1.18×**. That is below 1.3×, and merged equals the bare base (25.77) within noise.
  - So at n = 1 the only cost being measured is the native LoRA path's own overhead: about 15 % of goodput and 15–17 % of throughput.
- **Configurations that reload weights** (merged with more adapters than copies, and model swap) are at least 36× and up to more than 100× below native in goodput on every workload. That clears 1.3× trivially, as the owner predicted. Their exact values are bounds:
  - goodput < 0.5 req/s at 20 adapters;
  - goodput < 0.125 req/s at 128 adapters, Zipf 1.2 (< 0.25 at Zipf 0.8, truncated).

## Setup

- **Model and adapters:** Qwen/Qwen3-1.7B with 1/20/128 rank-16 all-linear adapters.
- **Traffic:** 512 in / 128 out tokens, Poisson arrivals.
- **SLO:** TTFT ≤ 1 s and TPOT ≤ 50 ms, measured from the scheduled send.
- **Memory (equal_knob):** 12 GiB per configuration (`gpu_memory_utilization` 0.7537 in total).
  - Merged gets 2 copies at 6 GiB each, and 1 copy at n = 1.
  - Swap gets 1 copy.
- **Engine:** vLLM 0.34.0, max 16 GPU adapter slots (native), 128 CPU slots, max batch 64.
- **Goodput:** dense design, 4 rates × 3 repeats × 60 s around the coarse bracket, excluding the first 15 s, crossing at 95 % attainment, block-bootstrap 95 % CI.
- **Throughput:** closed loop at concurrency 8 and 32, 60 s with 10 s warm-up, counting requests sent and completed inside the 50 s window.
- **Cell order** (owner, C39): the cells without reloads ran first, then the swap-heavy cells, each capped at 30 min wall time.

Configurations (docs/BASELINES.md):

| configuration | what runs |
|---|---|
| native | vLLM's multi-LoRA path; adapters registered at runtime |
| base | the bare base model, no adapters, every request served by the base |
| merged | k vLLM processes, each serving a merged checkpoint; adapter j → copy j mod k; a copy swaps checkpoints in place (`reload_weights`) when a request for another of its adapters comes in |
| swap | one vLLM process, one merged checkpoint at a time, swapping in place |

## Results

### Goodput (req/s at 95 % SLO attainment; TTFT 1 s, TPOT 50 ms) and native ÷ configuration

| n | Zipf | configuration | reloads weights | goodput | 95 % CI | native ÷ config | KV tokens | status |
|---|---|---|---|---|---|---|---|---|
| 1 | — | native | no | 21.78 | 21.72–21.98 | 1.00 | 68608 | ok |
| 1 | — | base (n-independent) | no | 25.77 | 25.34–25.88 | 0.85 | 74240 | ok |
| 1 | — | merged | no | 25.76 | 25.36–25.87 | 0.85 | 75776 | ok |
| 1 | — | swap | no | 25.76 | 25.36–25.87 | 0.85 | 75776 | ok |
| 20 | 0.8 | native | no | 17.87 | 17.55–18.23 | 1.00 | 68608 | ok |
| 20 | 0.8 | base (n-independent) | no | 25.77 | 25.34–25.88 | 0.69 | 74240 | ok |
| 20 | 0.8 | swap | yes | < 0.50 | — | ≥ 35.74 | 75776 | truncated (wall cap 30 min: not enough time for a 240 s step before the deadline) |
| 20 | 1.2 | native | no | ≥ 19.07 | 18.94–19.07 | 1.00 | 68608 | above_grid |
| 20 | 1.2 | base (n-independent) | no | 25.77 | 25.34–25.88 | ≥ 0.74 | 74240 | ok |
| 20 | 1.2 | merged | yes | < 0.50 | — | ≥ 38.13 | 38912 | truncated (wall cap 30 min from 01:53:38 PST (C39): goodput search ended undetermined below 0.5 req/s (0.25 req/s invalid twice: first chunk held > 1 token); closed-loop throughput not measured (its first attempt tripped the guard on a harness bug, fixed after); recorded by hand at 02:17:20) |
| 20 | 1.2 | swap | yes | < 0.25 | — | ≥ 76.27 | 75776 | truncated (wall cap 30 min: not enough time for a 360 s step before the deadline) |
| 128 | 0.8 | native | no | 9.45 | 9.16–10.02 | 1.00 | 68608 | ok |
| 128 | 0.8 | base (n-independent) | no | 25.77 | 25.34–25.88 | 0.37 | 74240 | ok |
| 128 | 0.8 | merged | yes | < 0.25 | — | ≥ 37.79 | 38912 | truncated (wall cap 30 min: not enough time for a 360 s step before the deadline) |
| 128 | 1.2 | native | no | 12.66 | 12.25–13.21 | 1.00 | 68608 | ok |
| 128 | 1.2 | base (n-independent) | no | 25.77 | 25.34–25.88 | 0.49 | 74240 | ok |
| 128 | 1.2 | merged | yes | < 0.12 | — | ≥ 101.24 | 38912 | coarse search did not bracket: below the floor rate 0.1 |
| 128 | 1.2 | swap | yes | < 0.12 | — | ≥ 101.24 | 75776 | coarse search did not bracket: below the floor rate 0.1 |

### Closed-loop throughput and latency at fixed concurrency (TTFT from send)

| n | Zipf | configuration | conc | req/s | native ÷ config | out tok/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | swaps |
|---|---|---|---|---|---|---|---|---|---|
| 1 | — | native | 8 | 7.52 | 1.00 | 963 | 121 / 151 | 7.3 / 7.8 | — |
| 1 | — | base | 8 | 8.80 | 0.85 | 1126 | 99 / 124 | 6.2 / 6.7 | — |
| 1 | — | merged | 8 | 8.80 | 0.85 | 1126 | 99 / 125 | 6.2 / 6.8 | 0 |
| 1 | — | swap | 8 | 8.80 | 0.85 | 1126 | 99 / 125 | 6.2 / 6.8 | 0 |
| 1 | — | native | 32 | 17.92 | 1.00 | 2294 | 188 / 229 | 12.1 / 13.1 | — |
| 1 | — | base | 32 | 20.66 | 0.87 | 2644 | 162 / 259 | 10.5 / 11.3 | — |
| 1 | — | merged | 32 | 20.48 | 0.88 | 2621 | 162 / 177 | 10.5 / 11.5 | 0 |
| 1 | — | swap | 32 | 20.48 | 0.88 | 2621 | 162 / 177 | 10.5 / 11.5 | 0 |
| 20 | 0.8 | native | 8 | 6.72 | 1.00 | 860 | 134 / 173 | 8.2 / 9.2 | — |
| 20 | 0.8 | base | 8 | 8.80 | 0.76 | 1126 | 99 / 124 | 6.2 / 6.7 | — |
| 20 | 0.8 | swap | 8 | 0.00 | — | 0 | — / — | — / — | 12 |
| 20 | 0.8 | native | 32 | 14.72 | 1.00 | 1884 | 200 / 302 | 15.0 / 16.2 | — |
| 20 | 0.8 | base | 32 | 20.66 | 0.71 | 2644 | 162 / 259 | 10.5 / 11.3 | — |
| 20 | 0.8 | swap | 32 | 0.00 | — | 0 | — / — | — / — | 17 |
| 20 | 1.2 | native | 8 | 6.88 | 1.00 | 881 | 132 / 173 | 8.0 / 8.9 | — |
| 20 | 1.2 | base | 8 | 8.80 | 0.78 | 1126 | 99 / 124 | 6.2 / 6.7 | — |
| 20 | 1.2 | swap | 8 | 0.00 | — | 0 | — / — | — / — | 10 |
| 20 | 1.2 | native | 32 | 15.36 | 1.00 | 1966 | 197 / 266 | 14.3 / 15.7 | — |
| 20 | 1.2 | base | 32 | 20.66 | 0.74 | 2644 | 162 / 259 | 10.5 / 11.3 | — |
| 20 | 1.2 | swap | 32 | 0.00 | — | 0 | — / — | — / — | 20 |
| 128 | 0.8 | native | 8 | 6.24 | 1.00 | 799 | 177 / 234 | 8.6 / 9.5 | — |
| 128 | 0.8 | base | 8 | 8.80 | 0.71 | 1126 | 99 / 124 | 6.2 / 6.7 | — |
| 128 | 0.8 | merged | 8 | 0.32 | 19.50 | 41 | 12344 / 33242 | 10.7 / 11.3 | 33 |
| 128 | 0.8 | native | 32 | 10.60 | 1.00 | 1357 | 539 / 2154 | 14.8 / 16.3 | — |
| 128 | 0.8 | base | 32 | 20.66 | 0.51 | 2644 | 162 / 259 | 10.5 / 11.3 | — |
| 128 | 0.8 | merged | 32 | 0.14 | 75.71 | 18 | 11642 / 24983 | 7.5 / 9.2 | 47 |
| 128 | 1.2 | native | 8 | 6.56 | 1.00 | 840 | 160 / 203 | 8.2 / 9.0 | — |
| 128 | 1.2 | base | 8 | 8.80 | 0.75 | 1126 | 99 / 124 | 6.2 / 6.7 | — |
| 128 | 1.2 | merged | 8 | 0.64 | 10.25 | 82 | 8003 / 23501 | 7.4 / 11.5 | 42 |
| 128 | 1.2 | swap | 8 | 0.36 | 18.22 | 46 | 14317 / 19582 | 5.4 / 5.9 | 32 |
| 128 | 1.2 | native | 32 | 13.10 | 1.00 | 1677 | 226 / 1994 | 15.9 / 17.1 | — |
| 128 | 1.2 | base | 32 | 20.66 | 0.63 | 2644 | 162 / 259 | 10.5 / 11.3 | — |
| 128 | 1.2 | merged | 32 | 0.38 | 34.47 | 49 | 13134 / 33703 | 5.6 / 6.5 | 39 |
| 128 | 1.2 | swap | 32 | 0.00 | — | 0 | — / — | — / — | 26 |

### Spread — all configurations (max ÷ min on the same workload)

| metric | n | Zipf | spread | best | worst |
|---|---|---|---|---|---|
| goodput | 128 | 1.2 | ≥ 206.15x | base | merged |
| throughput c32 | 128 | 0.8 | 147.57x | base | merged |
| goodput | 20 | 1.2 | ≥ 103.08x | base | swap |
| goodput | 128 | 0.8 | ≥ 103.08x | base | merged |
| throughput c32 | 128 | 1.2 | 54.37x | base | merged |
| goodput | 20 | 0.8 | ≥ 51.54x | base | swap |
| throughput c8 | 128 | 0.8 | 27.50x | base | merged |
| throughput c8 | 128 | 1.2 | 24.44x | base | swap |
| throughput c32 | 20 | 0.8 | 1.40x | base | native |
| throughput c32 | 20 | 1.2 | 1.35x | base | native |
| throughput c8 | 20 | 0.8 | 1.31x | base | native |
| throughput c8 | 20 | 1.2 | 1.28x | base | native |
| goodput | 1 | — | 1.18x | base | native |
| throughput c8 | 1 | — | 1.17x | base | native |
| throughput c32 | 1 | — | 1.15x | base | native |

**GO criterion (all configurations): MET** — 11 of 15 workload/metric comparisons with spread ≥ 1.3x; largest ≥ 206.15x (goodput, n=128, base vs merged)

### Spread — without model swap (max ÷ min on the same workload)

| metric | n | Zipf | spread | best | worst |
|---|---|---|---|---|---|
| goodput | 128 | 1.2 | ≥ 206.15x | base | merged |
| throughput c32 | 128 | 0.8 | 147.57x | base | merged |
| goodput | 128 | 0.8 | ≥ 103.08x | base | merged |
| throughput c32 | 128 | 1.2 | 54.37x | base | merged |
| goodput | 20 | 1.2 | ≥ 51.54x | base | merged |
| throughput c8 | 128 | 0.8 | 27.50x | base | merged |
| throughput c8 | 128 | 1.2 | 13.75x | base | merged |
| goodput | 20 | 0.8 | 1.44x | base | native |
| throughput c32 | 20 | 0.8 | 1.40x | base | native |
| throughput c32 | 20 | 1.2 | 1.35x | base | native |
| throughput c8 | 20 | 0.8 | 1.31x | base | native |
| throughput c8 | 20 | 1.2 | 1.28x | base | native |
| goodput | 1 | — | 1.18x | base | native |
| throughput c8 | 1 | — | 1.17x | base | native |
| throughput c32 | 1 | — | 1.15x | base | native |

**GO criterion (without model swap): MET** — 11 of 15 workload/metric comparisons with spread ≥ 1.3x; largest ≥ 206.15x (goodput, n=128, base vs merged)

### Spread — without any cell that reloads weights during the run (max ÷ min on the same workload)

| metric | n | Zipf | spread | best | worst |
|---|---|---|---|---|---|
| goodput | 128 | 0.8 | 2.73x | base | native |
| goodput | 128 | 1.2 | 2.04x | base | native |
| throughput c32 | 128 | 0.8 | 1.95x | base | native |
| throughput c32 | 128 | 1.2 | 1.58x | base | native |
| goodput | 20 | 0.8 | 1.44x | base | native |
| throughput c8 | 128 | 0.8 | 1.41x | base | native |
| throughput c32 | 20 | 0.8 | 1.40x | base | native |
| throughput c32 | 20 | 1.2 | 1.35x | base | native |
| throughput c8 | 128 | 1.2 | 1.34x | base | native |
| throughput c8 | 20 | 0.8 | 1.31x | base | native |
| throughput c8 | 20 | 1.2 | 1.28x | base | native |
| goodput | 1 | — | 1.18x | base | native |
| throughput c8 | 1 | — | 1.17x | base | native |
| throughput c32 | 1 | — | 1.15x | base | native |

**GO criterion (without any cell that reloads weights during the run): MET** — 10 of 14 workload/metric comparisons with spread ≥ 1.3x; largest 2.73x (goodput, n=128, base vs native)

### Cells

| cell | knobs | footprint GiB | swap transient MiB | adapter check | cold attainment | truncated | probes flagged for late sends |
|---|---|---|---|---|---|---|---|
| base | {'gpu_memory_utilization': 0.7537} | 11.81 | — | skipped | 1.000 | — | — |
| merged-n1 | {'copies': 1, 'gpu_memory_utilization_per_copy': 0.7537, 'gpu_memory_utilization_total': 0.7537} | 11.98 | 0 | True | 1.000 | — | — |
| merged-n128-z0.8 | {'copies': 2, 'gpu_memory_utilization_per_copy': 0.3769, 'gpu_memory_utilization_total': 0.7537} | 11.93 | 1332 | True | 0.000 | wall cap 30 min: not enough time for a 360 s step before the deadline | — |
| merged-n128-z1.2 | {'copies': 2, 'gpu_memory_utilization_per_copy': 0.3769, 'gpu_memory_utilization_total': 0.7537} | 11.91 | 1336 | True | 0.012 | — | cold:2.0000: 31 of 168 sends late by > 5 ms (allowed 5; p99 send lag 47.40 ms); coarse:2.0000: 14 of 101 sends late by > 5 ms (allowed 5; p99 send lag 18.37 ms); coarse:1.0000: 17 of 50 sends late by > 5 ms (allowed 5; p99 send lag 37.76 ms); coarse:0.5000: 10 of 39 sends late by > 5 ms (allowed 5; p99 send lag 31.91 ms); coarse:0.1250: 7 of 39 sends late by > 5 ms (allowed 5; p99 send lag 14.08 ms) |
| merged-n20-z1.2 | {'copies': 2, 'gpu_memory_utilization_per_copy': 0.3769, 'gpu_memory_utilization_total': 0.7537} | 11.93 | 1332 | True | 0.014 | wall cap 30 min from 01:53:38 PST (C39): goodput search ended undetermined below 0.5 req/s (0.25 req/s invalid twice: first chunk held > 1 token); closed-loop throughput not measured (its first attempt tripped the guard on a harness bug, fixed after); recorded by hand at 02:17:20 | cold:4.0000: 15 of 355 sends late by > 5 ms (allowed 5; p99 send lag 23.11 ms); coarse:1.0000: 11 of 50 sends late by > 5 ms (allowed 5; p99 send lag 26.65 ms) |
| native-n1 | {'gpu_memory_utilization': 0.7537} | 11.94 | — | True | 1.000 | — | — |
| native-n128-z0.8 | {'gpu_memory_utilization': 0.7537} | 11.93 | — | True | 1.000 | — | — |
| native-n128-z1.2 | {'gpu_memory_utilization': 0.7537} | 11.93 | — | True | 1.000 | — | — |
| native-n20-z0.8 | {'gpu_memory_utilization': 0.7537} | 11.94 | — | True | 1.000 | — | — |
| native-n20-z1.2 | {'gpu_memory_utilization': 0.7537} | 11.94 | — | True | 1.000 | — | — |
| swap-n128-z1.2 | {'copies': 1, 'gpu_memory_utilization_per_copy': 0.7537, 'gpu_memory_utilization_total': 0.7537} | 11.98 | 666 | True | 0.013 | — | cold:1.0000: 9 of 79 sends late by > 5 ms (allowed 5; p99 send lag 26.48 ms); coarse:0.2500: 20 of 39 sends late by > 5 ms (allowed 5; p99 send lag 52.97 ms); coarse:0.1250: 25 of 39 sends late by > 5 ms (allowed 5; p99 send lag 124.47 ms) |
| swap-n20-z0.8 | {'copies': 1, 'gpu_memory_utilization_per_copy': 0.7537, 'gpu_memory_utilization_total': 0.7537} | 11.98 | 666 | True | 0.000 | wall cap 30 min: not enough time for a 240 s step before the deadline | cold:1.0000: 20 of 79 sends late by > 5 ms (allowed 5; p99 send lag 34.95 ms); coarse:1.0000: 6 of 50 sends late by > 5 ms (allowed 5; p99 send lag 15.73 ms); coarse:0.5000: 19 of 39 sends late by > 5 ms (allowed 5; p99 send lag 47.14 ms) |
| swap-n20-z1.2 | {'copies': 1, 'gpu_memory_utilization_per_copy': 0.7537, 'gpu_memory_utilization_total': 0.7537} | 11.98 | 666 | True | 0.000 | wall cap 30 min: not enough time for a 360 s step before the deadline | cold:1.0000: 24 of 79 sends late by > 5 ms (allowed 5; p99 send lag 41.22 ms); cold:1.0000: 18 of 79 sends late by > 5 ms (allowed 5; p99 send lag 36.50 ms); coarse:0.2500: 8 of 39 sends late by > 5 ms (allowed 5; p99 send lag 31.36 ms); coarse:0.1250: 21 of 39 sends late by > 5 ms (allowed 5; p99 send lag 30.89 ms) |

### Coarse probes of truncated or bracket-only cells (rate: attainment, stationary)

- merged-n128-z0.8: 0.25: 0.026 (not stationary), 0.5: 0.026 (not stationary), 1: 0.000
- merged-n128-z1.2: 0.125: 0.590, 0.25: 0.410, 0.5: 0.231, 1: 0.060 (not stationary), 2: 0.020 (not stationary)
- merged-n20-z1.2: 0.5: 0.077 (not stationary), 1: 0.060 (not stationary), 2: 0.000, 4: 0.028 (not stationary)
- swap-n128-z1.2: 0.125: 0.538, 0.25: 0.077, 0.5: 0.026 (not stationary), 1: 0.000 (not stationary)
- swap-n20-z0.8: 0.5: 0.026, 1: 0.020 (not stationary)
- swap-n20-z1.2: 0.25: 0.179 (not stationary), 0.5: 0.026 (not stationary), 1: 0.000 (not stationary)

### Notes on reading the tables

- **"reloads weights"** marks cells that swap full model checkpoints during the run: swap, and merged with
  n > copies.
  - Native at 128 adapters pages adapters through its 16 GPU slots. Those are small adapter weights, not
    model checkpoints, so native counts as "no reloads".
  - At n = 1 the "swap" row is the same merged-n1 cell: one merged model, nothing to swap.
- **Ratios marked ≥** come from bounds: a dense crossing above the grid, a search stopped at its floor, or a
  truncated cell.
  - Spreads are computed only from ratios that are true lower bounds.
  - Base vs native at n = 20, Zipf 1.2 is therefore missing from the spread table. Using native's coarse upper
    bound of 20.18 req/s, it is 1.28–1.35×.
- **The closed-loop throughput of swap cells reads 0.00 req/s.** No request sent in the 50 s window finished
  inside it, because a request waits 13–60 s for its swap. These configurations can't be measured with a 60 s
  window.
  - Measured as completions ÷ time to the last completion, the swap-heavy closed-loop probes ran at
    0.09–0.96 req/s:

    | cell | c8 | c32 |
    |---|---|---|
    | merged-n20-z1.2 | 0.24 | — |
    | merged-n128-z1.2 | 0.80 | 0.96 |
    | swap-n20-z1.2 | 0.17 | 0.92 |
    | swap-n128-z1.2 | 0.46 | 0.25 |
    | merged-n20-z0.8 | 0.37 | 0.58 |
    | swap-n20-z0.8 | 0.09 | 0.13 |

  - These figures are rough: they include the drain after the window.
- **Closed-loop throughput is quantized.** With equal request lengths the 32 requests finish in waves. Native
  n20 and the v0.34.0 smoke test both gave exactly 15.36 req/s, which is 24 waves in 50 s. The resolution is
  ≈ 0.64 req/s (≈ 4 %) at c32.
- **Probes flagged for late sends** are merged/swap probes only (C38).
  - Each swap reads a 3.4 GB merged checkpoint. The 20 adapters' checkpoints take 68 GB, the 128 adapters'
    take 435 GB, and the page cache is 21 GB.
  - On WSL2 this stalls the whole VM, the load client included (one stall was 810 ms).
  - These probes stay valid and are listed in the cells table. Native and base cells keep the invalidating gate.
- **Memory.** Every configuration's ready footprint is within its 12 GiB budget (11.8–12.0 GiB). Native's
  loaded peak reached 12.37 GiB.
  - Each reload briefly stages about 666 MiB per copy on top of that. It is measured per cell and allowed for in
    the guard (C38). The budget is not recalibrated for it.
- **The foreign-load guard never saw foreign load tonight.** All four trips were our own engine (C38, C40),
  each fixed and the run resumed:
  - two from swap memory: one copy, then both copies at once;
  - one from the closed-loop path missing that allowance;
  - one from the proxy swapping for requests whose client had already left.

  In every trip utilization was 0 % in the idle windows, except the last one, whose 9 % was those proxy swaps.
  Memory came back to its pre-launch level once our engine had exited. The pre-launch idle memory limit was
  raised to 3 GiB (C35) after the owner confirmed the machine was free at 2.6 GiB static desktop use.

## Pairwise table restricted to configurations that serve the adapters (added 2026-11-26, Task 6 review)

The review pointed out that bare base serves no adapter. Its numbers measure what a paper *reports* when it
calls the base model "vLLM", not a serving system that answers adapter requests. This table therefore keeps
only configurations that return each adapter's output: native, merged and swap.

Goodput is in req/s at 95 % attainment, with the 95 % CI where the dense design produced one.

| n | Zipf | native (max_loras 16) | merged | swap | adapter-serving comparison |
|---|---|---|---|---|---|
| 1 | — | 21.78 [21.72–21.98] | 25.76 [25.36–25.87] (1 copy) | = merged (nothing to swap) | **merged ÷ native = 1.18×** |
| 20 | 1.2 | 19.07–20.18 (bracket) | < 0.5 (2 copies; truncated) | < 0.25 (truncated) | bound only |
| 20 | 0.8 | 17.87 [17.55–18.23] | failed (CUDA error in a reload) | < 0.5 (truncated) | bound only |
| 128 | 1.2 | 12.66 [12.25–13.21] | < 0.125 (2 copies; search floor) | < 0.125 (search floor) | bound only |
| 128 | 0.8 | 9.45 [9.16–10.02] | < 0.25 (truncated) | not run | bound only |

How to read it:

- **The only adapter-serving pair without weight reloads is merged vs native at n = 1: 1.18×.** That is
  below the 1.3× criterion.
- **Merged with more adapters than copies, and swap, are reported as absolute bounds, not as ratios.**
  - Each reload reads a 3.4 GB merged checkpoint from disk.
  - The checkpoints take 68 GB for 20 adapters and 435 GB for 128, against a 21 GB page cache, so a reload
    took 2–20 s.
  - Their goodput on this box is set by disk and page-cache throughput (and by WSL2 VM stalls). That is a
    property of this machine, not of the baseline choice.
  - On a server whose RAM holds the checkpoints, the same configurations would reload far faster. They need
    their own measurement there before any ratio is claimed.
- **The bare-base spreads above (1.18–2.73×) are a different claim.**
  - They measure how much a paper overstates the baseline when "vLLM" means the bare base model.
  - At 20 and 128 adapters they also include native's adapter-slot paging at max_loras = 16. That is the
    residency effect (CLIMB), not a baseline-choice effect.
  - Task 6 separates the two with a max_loras sweep (native-best). See PILOT2.md.

## Not completed

- **merged-n20-z0.8: failed** at 06:38. One of its two vLLM copies hit `torch.AcceleratorError: CUDA error:
  unknown error` (a sticky CUDA error) during a `reload_weights` and exited, so the proxy reset the connection.
  - Before that it had measured closed-loop throughput: 0.20 req/s at c8 and 0.30 req/s at c32 (windowed).
  - Its coarse search had reached 2 req/s (invalid: 14 errors).
  - Not retried: no time before 07:45. Whether this recurs is open.
- **swap-n128-z0.8: not run.** It started at 07:33 and stopped at the 07:45 deadline after its cold probe
  (1 req/s: 1.3 % attainment).
- **Truncated at the 30 min cap**, valid probes kept (coarse probes listed above): merged-n20-z1.2,
  swap-n20-z1.2, swap-n20-z0.8 and merged-n128-z0.8.
- **Below the 0.1 req/s floor**, search finished: merged-n128-z1.2 and swap-n128-z1.2.
- **SGLang dense cell: skipped** (owner priority, 2026-11-25).

## Old vLLM releases (versions-smoke): does not run here

| release | result | reason |
|---|---|---|
| **0.34.0** | **runs** | Probe at 4 req/s, 239 requests: attainment 100 %. Recorded invalid under the old send-lag gate (p99 6.5 ms > 5 ms); valid under C36 (5 of 239 late). Closed-loop c32: 15.36 req/s. The first attempt crashed on a harness bug (WSL2 wall-clock step in the CPU sampler, fixed in e2fa4f3). |
| **0.29.0** | **does not run here** | (1) The V2 model runner needs pinned host memory for its UVA buffers. vLLM turns that off on WSL2 unless `VLLM_WSL2_ENABLE_PIN_MEMORY=1`. (2) With it on, FlashInfer's sampler JIT needs nvcc (in-repo CUDA_HOME, C37). (3) Pinning nvcc to 13.2.78 to match cuda-toolkit 13.2.1 got past the header mismatch, but ptxas still fails: `Unsupported .version 9.5; current version is '9.2'`. Some CUDA 13.5 component in the venv still generates the PTX. The V1-runner variant failed the same way. Retry after the pilot was not possible: no time was left before 07:45. |
| **0.9.0.1** | **does not run here** | Default path: Triton 3.3.0 (pinned by torch 2.7.0+cu128) fails to compile vLLM's LoRA shrink kernel for sm_120 (`TritonGPUAccelerateMatmul` pass). `VLLM_ATTENTION_BACKEND=TRITON_ATTN_VLLM_V1`: torch.compile fails ("failed to get the hash of the compiled graph"). Using a newer Triton would no longer be the 0.9.0.1 release. |

**Consequence for the paper plan:**
- Every release a 2023–2025 paper used needs an A100 or L40S, including 0.9.0.1.
- 0.29.0 (ServerlessLoRA) probably runs on native Linux, or here once its CUDA wheels are made consistent.

The release table in docs/BASELINES.md is updated.

## What happened during the night

- **00:05:** the GPU was busy with 5.6 GiB and 40–60 % utilization, not ours, so nothing launched.
  - The owner said the machine was free at 00:35. Static desktop memory of 2.6 GiB was over the 2.5 GiB limit, which was raised to 3 GiB (C35).
  - The chain started at 00:37.
- **00:37–01:07:** old-release smoke test (above). Harness fixes:
  - CPU sampler on the monotonic clock;
  - send-lag gate counts late sends (C36);
  - in-repo CUDA_HOME for pinned venvs (C37).
- **01:07–02:17:** native-n20 finished. merged-n20 tripped the guard three times, all on our own swap memory and fixed (C38). It was recorded as truncated near its cap (C39).
- **02:17–04:55:** owner order (C39): base, native-n1, merged-n1, native-n128 (Zipf 1.2), native-n20 and native-n128 (Zipf 0.8). Every cell finished.
- **04:55–07:45:** swap-heavy cells with 30 min caps.
  - merged-n128-z1.2 and swap-n128-z1.2 finished, with their search stopped at the 0.1 req/s floor.
  - swap-n20 (both Zipfs) truncated at the cap.
  - The proxy fix (C40) came after a guard trip at 05:26.
  - merged-n20-z0.8 failed at 06:38: one of its two vLLM copies hit `CUDA error: unknown error` (sticky) during a `reload_weights` and exited. The GPU was healthy afterwards and the next cell ran normally.
  - merged-n128-z0.8 truncated at its cap at 07:38.
  - swap-n128-z0.8 launched at 07:33, before the cutoff, and stopped at the deadline; its last probe ended at
    07:47 and the engine exited at 07:49.
  - No engine launched after 07:45.
