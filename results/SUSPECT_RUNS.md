# Suspect runs

**Incident, 2026-11-24:** the owner reports that a video game was running on the same Windows host
and GPU for part of the evening, closed at about **21:16 PST**. The start time is unknown, probably
within the 1–2 hours before that. Every probe, load run and send-lag measurement taken **before
21:20 PST (05:20 UTC)** is therefore **possibly contaminated**: slower than the engine would be on
an idle machine, with client-side send-lag spikes.

Nothing has been deleted or modified. This file only labels runs. The stage-0 numbers that count
are the reruns after 21:20 PST, made with the foreign-load guard (STAGE0.md, docs/DESIGN.md).

## What the logs can and cannot say

- Every run directory has an `nvidia-smi.txt` snapshot taken before its engine launched. From
  19:58 to 21:13 PST they all show **1.5–1.66 GiB used and 0 % GPU utilization**. Engine
  `gpu_before_launch_mib` and `gpu_after_shutdown_mib` agree. Task 1 (SMOKE.md) idle readings
  fell from 3.1 GB at 18:25 to 1.6 GB at 19:58. That could be the game, or just the desktop.
- These are instantaneous samples, taken only *between* runs. No GPU memory or utilization was
  sampled *during* runs before the guard existed. It is also unverified that WSL2's NVML totals
  include a Windows game's memory and utilization. **So the logs cannot bound the window.** A
  game that was paused, minimized, or running only during runs would leave no trace in them.
- The only anomalies seen: SGLang's first probe of each search at 20:43 and 20:48 PST had
  10–61 ms send lag on 3–5 requests and higher server latency (TTFT p99 0.5 s vs 0.08 s on the
  retry). A dedicated reproduction at 21:05 PST showed none. vLLM probes before that showed none.
- Indirect check, planned: the guarded reruns repeat the same plans (same seeds). Large
  differences against the runs below would point to contamination. Agreement would suggest
  little effect but wouldn't prove it.

## Runs (UTC timestamp in the name; times are PST)

| run | started | kind | what is affected |
|---|---|---|---|
| `20261125T035806Z_vllm_dbg-first` | 19:58 | debug load run | timing-sensitive: latency, goodput, send lag, startup time |
| `20261125T035939Z_sglang_dbg-first` | 19:59 | debug load run | timing-sensitive: latency, goodput, send lag, startup time |
| `20261125T040010Z_sglang_dbg-first` | 20:00 | debug load run | timing-sensitive: latency, goodput, send lag, startup time |
| `20261125T040159Z_sglang_dbg-calib` | 20:01 | debug load run | timing-sensitive: latency, goodput, send lag, startup time |
| `20261125T040546Z_vllm_corr` | 20:05 | correctness (logprobs) | logprob values are not timing-sensitive; wall times inside are |
| `20261125T040907Z_vllm_corr-reanalysis` | 20:09 | empty dir (failed --from-run argument) | none |
| `20261125T040915Z_vllm_corr-reanalysis` | 20:09 | correctness (logprobs) | logprob values are not timing-sensitive; wall times inside are |
| `20261125T041020Z_vllm_corr-reanalysis2` | 20:10 | correctness (logprobs) | logprob values are not timing-sensitive; wall times inside are |
| `20261125T041114Z_sglang_corr` | 20:11 | correctness (logprobs) | logprob values are not timing-sensitive; wall times inside are |
| `20261125T041302Z_sglang_corr-determ` | 20:13 | correctness (logprobs) | logprob values are not timing-sensitive; wall times inside are |
| `20261125T041520Z_vllm_dbg-cell-r16` | 20:15 | debug load run | timing-sensitive: latency, goodput, send lag, startup time |
| `20261125T041723Z_vllm_cell-q17b-128xr16all-zipf1.2-i512-o128` | 20:17 | goodput search | timing-sensitive: latency, goodput, send lag, startup time |
| `20261125T043033Z_vllm_cell-q17b-128xr16all-zipf0.8-i512-o128` | 20:30 | goodput search | timing-sensitive: latency, goodput, send lag, startup time |
| `20261125T044253Z_sglang_cell-q17b-128xr16all-zipf1.2-i512-o128` | 20:42 | goodput search | timing-sensitive: latency, goodput, send lag, startup time |
| `20261125T044805Z_sglang_cell-q17b-128xr16all-zipf0.8-i512-o128` | 20:48 | goodput search | timing-sensitive: latency, goodput, send lag, startup time |
| `20261125T050520Z_sglang_repro-send-lag-after-start` | 21:05 | repro (send lag) | timing-sensitive: latency, goodput, send lag, startup time |
| `20261125T051328Z_vllm_repro-send-lag-after-start` | 21:13 | repro (send lag) | timing-sensitive: latency, goodput, send lag, startup time |
| `smoke/*.json` (Task 1, SMOKE.md) | 18:30–18:52 | smoke test | startup times, adapter load times, GPU memory deltas |
