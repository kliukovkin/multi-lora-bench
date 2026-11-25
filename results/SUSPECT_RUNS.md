# Suspect runs

**Incident, 2026-11-24.** A video game ran on the same Windows host and GPU. Per the owner's
**corrected** account, it ran for **only a couple of minutes**, right before it was closed at about
**21:16 PST**. An earlier version of this file (see git history) assumed 1–2 hours from the
owner's first estimate, which was a guess and wrong, and marked every run before 21:20 PST.

**Possibly contaminated:** runs whose time span overlaps roughly **21:10–21:20 PST**. These
two runs are timing-sensitive (send lag, latency):

| run | started (PST) | last file written (PST) |
|---|---|---|
| `20261125T050520Z_sglang_repro-send-lag-after-start` | 21:05 | 21:13 |
| `20261125T051328Z_vllm_repro-send-lag-after-start` | 21:13 | 21:21 |

Both are the send-lag reproduction script. Neither showed any send-lag spike: every window had
p99 at most 0.72 ms. So contamination would not change their conclusions, but they are not
used as evidence of a clean machine.

**Every earlier run tonight, before 21:10 PST, is not known to be affected.** That includes
the Task 1 smoke tests, the debug runs, the correctness checks, and the four goodput searches
of 20:17–21:00. In particular, the SGLang send-lag spikes and slow first probes at 20:43–20:50
PST are **not** explained by the game. They remain unexplained (STAGE0.md).

Nothing has been deleted or modified. All runs after 21:20 PST were made with the foreign-load
guard (docs/DESIGN.md).

Runs before 21:10 PST that are not suspect: 15 directories, `results/20261125T0358*` through
`results/20261125T0448*`, plus `smoke/` (Task 1).
