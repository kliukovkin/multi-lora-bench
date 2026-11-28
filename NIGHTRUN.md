# NIGHTRUN.md: night run 2026-11-27 → 28 (branch `nightrun-2026-11-27`)

Stage 0 only: RTX 5080 16 GB under WSL2, shared with the owner's Windows desktop. **None of these numbers go into the
paper.** Setup as night 2: vLLM 0.34.0, Qwen3-1.7B, r16 adapters, 12 GiB equal_knob budget. main, PILOT.md and
PILOT2.md are not touched. Nothing was filed or sent anywhere. Design and harness decisions: docs/DECISIONS.md C47
and C48.

## Bottom line

- **Drift:** it reproduces as a slow creep, not as 8 %. Over 22:13–05:04:
  - goodput −0.7 %;
  - attainment at 19.14 req/s 0.82 → 0.56;
  - TPOT p50 +4 %.
  - Server and client restarts do not reset it. Thermal, clocks, power, server state and visible background load
    do not track it; desktop GPU use only explains two short dips. WSL2 free memory and page cache move with time
    and cannot be separated from it.
  - Verdict: none of the candidates, with a VM-level cause suspected but untested.
- **Energy:** at the knee, 0.11 J per output token (NVML counter) at ~243 W. Closed loop: 0.375 / 0.163 / 0.101
  J/token at concurrency 4 / 16 / 64. The two NVML sources differ by a constant 5 %, and on WSL2 the counter must
  not be polled.
- **Goal 2:** S-LoRA reached run, Punica reached run, dLoRA failed to build. In none of the three does the "vLLM
  baseline" serve a trained adapter.

## What ran

| block | PST | what | outcome |
|---|---|---|---|
| Goal 1 + 1b core | 22:09–00:37 | `matrices/nightrun-drift.yaml`, order a01–a04, b (10 rounds + closed-loop sweep), a05–a08 | 18 rounds, all valid; 1 utilization pause (00:00–00:12, see below) |
| Goal 2 | 00:40–00:53 | S-LoRA, Punica, dLoRA baseline smoke tests in separate venvs (`third_party/goal2/`, git-ignored) | see Goal 2 |
| Goal 1 extension (C48) | 01:02–05:10 | `matrices/nightrun-ext.yaml`, fresh-server rounds x01… | 30 rounds x01–x30, 01:06–05:10, all valid. No foreign GPU process, no guard trip. Goodput 18.45–18.54, drifting down; attainment at 19.14 0.78 → 0.56 (see the hourly table). The 30 cells finished at 05:10 and no further GPU work was started (C49) |

**Reference cell:** native vLLM, 20 adapters, Zipf 1.2, 16 slots (max_loras 16). Night 2 measured it at 18.58
[18.56–18.63] (`native-n20-z1.2-recentred`).

**One round:**
- one dense grid of 5 rates (17.01, 17.69, 18.40, 19.14, 19.90 req/s), 60 s each with the first 15 s excluded;
- an isotonic 95 % crossing with a block-bootstrap CI, as in group B;
- the **identical workload every round** (seed 0, order_seed 21).

**Regimes:**
- (a): a fresh server per round (launch, calibration, high-water, touch-all, warmup);
- (b): one long-lived server running 10 rounds back to back.

**Per-round logging:**
- `results/nightrun-2026-11-27/telemetry.jsonl`, every 2 s:
  - NVML temperature, SM/memory clocks, power, utilization, memory and throttle reasons;
  - WSL2 MemFree, MemAvailable and page cache (Cached);
  - CPU busy, steal and PSI, plus `/proc/cpuinfo` MHz.
- `wincounters.jsonl`, every ~17 s (Windows host):
  - per-process GPU-engine utilization;
  - CPU %, CPU performance % (actual clock against nominal) and available memory.
- `snapshots.jsonl`, at every cell and round boundary: top processes and the Windows GPU process list.
- The report joins these to each round's probe windows (`scripts/analysis/nightrun_report.py` →
  `results/nightrun-2026-11-27/report.md`, `rounds.json`).
- CPU frequency is not really visible:
  - WSL2 reports a fixed 4400 MHz;
  - Windows "% Processor Performance" (115–122 %, i.e. boost) is the usable CPU-clock signal.
- Other GPU processes are visible only through the Windows counters.
  - NVML inside WSL lists no processes.
  - Our own engine appears on Windows as `vmwp` (the WSL VM worker process).

## Goal 1: drift

### Per-round table (core block)

Telemetry columns are means over the round's probe windows (load only). TPOT p50 is at the lowest rate, 17.01,
where nothing queues, so it is a direct decode-speed measure.

All 48 rounds. The full table, with memory clock, CPU busy, CPU MHz (WSL2 reports a fixed 4400) and Windows CPU %, is in `results/nightrun-2026-11-27/report.md`. Rounds x01–x30 are the extension (C48), all regime (a).

| round | regime | start PST | goodput req/s [95 % CI] | att @ 18.40 | att @ 19.14 | TPOT p50 @ 17.01 ms | TTFT p50 @ 18.40 ms | GPU °C (max) | SM MHz | power W | util % | GPU mem.used MiB | Win CPU perf % | WSL MemFree / page cache MiB | foreign GPU % max (process) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a01 | a | 22:13 | 18.57 [18.49–19.16] | 0.990 | 0.818 | 20.67 | 129 | 61.2 (67) | 2741 | 248 | 89.5 | 15103 | 121 | 14073 / 8933 | 0 |
| a02 | a | 22:21 | 18.68 [18.54–19.18] | 0.995 | 0.878 | 20.66 | 111 | 61.5 (67) | 2724 | 249 | 88.8 | 15103 | 122 | 13989 / 9027 | 0 |
| a03 | a | 22:30 | 18.67 [18.53–19.17] | 0.990 | 0.882 | 20.68 | 128 | 61.9 (67) | 2743 | 251 | 89.2 | 15103 | 120 | 13992 / 9032 | 0 |
| a04 | a | 22:38 | 18.58 [18.49–19.16] | 0.993 | 0.820 | 20.68 | 120 | 61.6 (67) | 2741 | 251 | 89.9 | 15103 | 120 | 13982 / 9040 | 0 |
| b:r01 | b | 22:46 | 18.77 [18.57–19.19] | 0.990 | 0.911 | 20.92 | 127 | 61.6 (67) | 2713 | 245 | 88.5 | 15102 | 119 | 13964 / 9049 | 0 |
| b:r02 | b | 22:52 | 18.63 [18.51–19.17] | 0.990 | 0.862 | 20.85 | 127 | 62.6 (67) | 2723 | 250 | 88.3 | 15116 | 120 | 13943 / 9062 | 0 |
| b:r03 | b | 22:58 | 18.57 [18.48–19.16] | 0.993 | 0.809 | 20.87 | 124 | 62.8 (67) | 2707 | 247 | 88.5 | 15140 | 119 | 13956 / 9068 | 0 |
| b:r04 | b | 23:03 | 18.60 [18.47–19.17] | 0.983 | 0.859 | 20.80 | 197 | 63.3 (67) | 2785 | 255 | 91.4 | 15103 | 119 | 13958 / 9072 | 0 |
| b:r05 | b | 23:09 | 18.57 [18.48–19.16] | 0.990 | 0.818 | 20.97 | 131 | 63.0 (68) | 2729 | 252 | 89.5 | 15103 | 119 | 13955 / 9076 | 0 |
| b:r06 | b | 23:15 | 18.56 [18.48–19.16] | 0.990 | 0.801 | 20.87 | 132 | 63.2 (67) | 2739 | 249 | 89.5 | 15103 | 119 | 13944 / 9083 | 0 |
| b:r07 | b | 23:21 | 18.34 [18.06–18.46] | 0.946 | 0.395 | 21.09 | 519 | 63.4 (68) | 2757 | 253 | 89.8 | 15004 | 120 | 13936 / 9090 | 1.8 (dwm) |
| b:r08 | b | 23:26 | 18.42 [18.30–18.47] | 0.963 | 0.381 | 23.14 | 473 | 63.3 (67) | 2734 | 250 | 88.8 | 14848 | 116 | 13931 / 9094 | 1.9 (dwm) |
| b:r09 | b | 23:32 | 18.61 [18.50–19.16] | 0.990 | 0.850 | 22.21 | 134 | 63.4 (67) | 2773 | 256 | 90.0 | 14850 | 120 | 13924 / 9098 | 0.9 (dwm, claude) |
| b:r10 | b | 23:38 | 18.63 [18.51–19.17] | 0.990 | 0.864 | 20.82 | 126 | 63.0 (68) | 2703 | 249 | 88.9 | 14850 | 118 | 13917 / 9102 | 0 |
| a05 | a | 23:51 | 18.66 [18.53–19.18] | 0.990 | 0.874 | 20.98 | 136 | 62.2 (68) | 2729 | 252 | 88.5 | 15156 | 118 | 14989 / 8126 | 0 |
| a06 | a | 00:15 | 18.55 [18.47–19.16] | 0.990 | 0.795 | 21.08 | 139 | 61.9 (67) | 2770 | 254 | 90.4 | 14832 | 117 | 14439 / 8641 | 0 |
| a07 | a | 00:23 | 18.54 [18.47–19.16] | 0.990 | 0.773 | 20.98 | 128 | 61.9 (67) | 2683 | 248 | 88.6 | 14831 | 118 | 14347 / 8730 | 0 |
| a08 | a | 00:31 | 18.52 [18.46–19.14] | 0.990 | 0.739 | 21.12 | 144 | 62.2 (68) | 2727 | 251 | 89.0 | 14832 | 120 | 14328 / 8735 | 0 |
| x01 | a | 01:06 | 18.54 [18.47–19.15] | 0.990 | 0.784 | 21.33 | 166 | 61.8 (68) | 2730 | 250 | 89.1 | 14494 | 120 | 14183 / 8657 | 0 |
| x02 | a | 01:14 | 18.49 [18.45–18.93] | 0.989 | 0.683 | 21.21 | 194 | 62.1 (67) | 2726 | 250 | 89.5 | 14494 | 121 | 14001 / 8869 | 0 |
| x03 | a | 01:23 | 18.51 [18.46–19.15] | 0.989 | 0.738 | 21.29 | 177 | 62.3 (68) | 2731 | 251 | 89.1 | 14494 | 120 | 14018 / 8879 | 0 |
| x04 | a | 01:31 | 18.48 [18.45–18.69] | 0.989 | 0.630 | 21.45 | 181 | 62.3 (68) | 2739 | 249 | 88.9 | 14486 | 117 | 14018 / 8881 | 0 |
| x05 | a | 01:39 | 18.49 [18.45–18.78] | 0.989 | 0.662 | 21.52 | 190 | 62.3 (68) | 2741 | 250 | 89.5 | 14489 | 119 | 13989 / 8903 | 0 |
| x06 | a | 01:47 | 18.50 [18.45–18.98] | 0.989 | 0.707 | 21.22 | 183 | 62.5 (68) | 2741 | 250 | 89.5 | 14505 | 120 | 13984 / 8909 | 0 |
| x07 | a | 01:56 | 18.49 [18.45–18.90] | 0.988 | 0.682 | 21.51 | 230 | 62.4 (68) | 2729 | 252 | 89.5 | 14505 | 119 | 13984 / 8914 | 0 |
| x08 | a | 02:04 | 18.49 [18.45–18.84] | 0.989 | 0.674 | 21.52 | 194 | 62.1 (68) | 2712 | 249 | 88.1 | 14497 | 121 | 13959 / 8919 | 0 |
| x09 | a | 02:12 | 18.50 [18.45–18.91] | 0.989 | 0.686 | 21.45 | 208 | 62.0 (68) | 2678 | 247 | 87.7 | 14505 | 119 | 13954 / 8931 | 0 |
| x10 | a | 02:20 | 18.50 [18.45–18.93] | 0.989 | 0.697 | 21.27 | 206 | 62.2 (68) | 2740 | 249 | 89.2 | 14505 | 119 | 13954 / 8936 | 0 |
| x11 | a | 02:29 | 18.48 [18.45–18.71] | 0.989 | 0.621 | 21.53 | 204 | 62.0 (68) | 2690 | 246 | 88.2 | 14505 | 117 | 13948 / 8944 | 0 |
| x12 | a | 02:37 | 18.49 [18.45–18.81] | 0.987 | 0.682 | 21.50 | 242 | 62.3 (68) | 2717 | 248 | 89.1 | 14505 | 117 | 13928 / 8952 | 0 |
| x13 | a | 02:45 | 18.48 [18.44–18.71] | 0.988 | 0.644 | 21.60 | 236 | 62.3 (68) | 2725 | 250 | 88.8 | 14512 | 119 | 13916 / 8960 | 0 |
| x14 | a | 02:53 | 18.47 [18.44–18.60] | 0.988 | 0.577 | 21.58 | 226 | 62.0 (67) | 2689 | 247 | 88.2 | 14512 | 121 | 13911 / 8965 | 0 |
| x15 | a | 03:01 | 18.46 [18.43–18.57] | 0.981 | 0.573 | 21.65 | 319 | 62.3 (68) | 2758 | 250 | 89.2 | 14512 | 121 | 13896 / 8970 | 0 |
| x16 | a | 03:10 | 18.47 [18.44–18.65] | 0.986 | 0.629 | 21.56 | 297 | 62.0 (68) | 2712 | 246 | 88.7 | 14512 | 120 | 13898 / 8979 | 0 |
| x17 | a | 03:18 | 18.46 [18.43–18.58] | 0.982 | 0.573 | 21.86 | 305 | 62.3 (68) | 2710 | 248 | 88.9 | 14512 | 117 | 13882 / 8987 | 0 |
| x18 | a | 03:26 | 18.48 [18.44–18.71] | 0.986 | 0.643 | 21.61 | 284 | 62.1 (68) | 2716 | 248 | 87.8 | 14430 | 117 | 13896 / 8991 | 0 |
| x19 | a | 03:34 | 18.47 [18.44–18.60] | 0.987 | 0.586 | 22.03 | 262 | 62.1 (68) | 2711 | 248 | 89.2 | 14504 | 119 | 13867 / 8996 | 0 |
| x20 | a | 03:42 | 18.47 [18.44–18.63] | 0.987 | 0.605 | 21.70 | 281 | 62.2 (68) | 2702 | 247 | 89.3 | 14516 | 121 | 13866 / 9001 | 0 |
| x21 | a | 03:51 | 18.46 [18.44–18.60] | 0.983 | 0.581 | 21.71 | 276 | 62.0 (67) | 2690 | 246 | 88.3 | 14517 | 120 | 13848 / 9009 | 0 |
| x22 | a | 03:59 | 18.47 [18.44–18.64] | 0.987 | 0.613 | 21.81 | 270 | 62.2 (68) | 2712 | 249 | 88.7 | 14517 | 120 | 13841 / 9021 | 0 |
| x23 | a | 04:07 | 18.47 [18.44–18.63] | 0.988 | 0.590 | 21.69 | 283 | 62.3 (68) | 2698 | 248 | 88.5 | 14517 | 121 | 13825 / 9028 | 0 |
| x24 | a | 04:15 | 18.47 [18.44–18.61] | 0.988 | 0.563 | 21.66 | 232 | 62.0 (68) | 2707 | 248 | 88.6 | 14509 | 120 | 13815 / 9038 | 0 |
| x25 | a | 04:23 | 18.46 [18.43–18.55] | 0.986 | 0.537 | 21.82 | 282 | 62.1 (67) | 2700 | 247 | 88.1 | 14517 | 120 | 13818 / 9050 | 0 |
| x26 | a | 04:32 | 18.45 [18.43–18.55] | 0.982 | 0.529 | 21.81 | 303 | 62.2 (68) | 2734 | 249 | 89.3 | 14517 | 120 | 13798 / 9054 | 0 |
| x27 | a | 04:40 | 18.46 [18.43–18.59] | 0.982 | 0.578 | 21.68 | 336 | 62.0 (68) | 2696 | 247 | 87.9 | 14517 | 119 | 13797 / 9060 | 0 |
| x28 | a | 04:48 | 18.46 [18.43–18.58] | 0.987 | 0.542 | 21.83 | 260 | 62.2 (68) | 2723 | 249 | 89.0 | 14509 | 117 | 13796 / 9075 | 0 |
| x29 | a | 04:56 | 18.45 [18.43–18.56] | 0.981 | 0.553 | 21.96 | 308 | 62.2 (68) | 2705 | 249 | 88.5 | 14518 | 117 | 13773 / 9086 | 0 |
| x30 | a | 05:04 | 18.46 [18.44–18.58] | 0.987 | 0.563 | 21.74 | 259 | 62.4 (67) | 2698 | 248 | 88.5 | 14517 | 118 | 13769 / 9092 | 0 |

Across the 48 rounds goodput ranges 18.34–18.77 (sd 0.080). Regime (a): n 38, mean 18.50, range 18.45–18.68. Regime (b): n 10, mean 18.57, range 18.34–18.77.

### Verdict

**The drift reproduces in kind but not in size. No measured variable other than time tracks it.**

**Size:**
- **Goodput (the 95 % crossing) barely moves.** First against last quarter of the 38 regime-(a) rounds:
  18.59 → 18.46 (−0.7 %). All 48 rounds lie within 18.34–18.77 (spread 2.3 %). That is nowhere near night 2's 8 %.
- **The crossing lies between the 18.40 and 19.14 grid points**, and attainment at 18.40 stays ≥ 0.98 in every
  round without desktop load. So it is insensitive to this kind of drift (C49).
- **Just above the knee, the drift is large:**
  - attainment at 19.14 falls 0.82 → 0.56;
  - TPOT p50 at 17.01 rises 20.9 → 21.8 ms (+4 %);
  - TTFT p50 at 18.40 roughly doubles, 124 → ~290 ms.

**Time of night (all 48 rounds, binned by start hour):**

| hour PST | rounds | goodput mean (min–max) | att @ 19.14 mean | TPOT p50 @ 17.01 ms | TTFT p50 @ 18.40 ms | SM MHz | util % |
|---|---|---|---|---|---|---|---|
| 22:00 | 7 (a01–b:r03) | 18.64 (18.57–18.77) | 0.854 | 20.76 | 124 | 2727 | 89.0 |
| 23:00 | 8 (b:r04–a05) | 18.55 (18.34–18.66) | 0.730 | 21.36 | 231 | 2744 | 89.5 |
| 00:00 | 3 (a06–a08) | 18.54 (18.52–18.55) | 0.769 | 21.06 | 137 | 2726 | 89.3 |
| 01:00 | 7 (x01–x07) | 18.50 (18.48–18.54) | 0.698 | 21.36 | 189 | 2734 | 89.3 |
| 02:00 | 7 (x08–x14) | 18.49 (18.47–18.50) | 0.654 | 21.49 | 217 | 2707 | 88.5 |
| 03:00 | 8 (x15–x22) | 18.47 (18.46–18.48) | 0.601 | 21.74 | 287 | 2714 | 88.8 |
| 04:00 | 7 (x23–x29) | 18.46 (18.45–18.47) | 0.556 | 21.78 | 286 | 2709 | 88.6 |
| 05:00 | 1 (x30) | 18.46 | 0.563 | 21.74 | 259 | 2698 | 88.5 |

**Shape:**
- A slow, roughly monotone creep: TPOT p50 rises about 0.18 ms/h (0.9 %/h) from 22:13 to 05:04. Spearman ρ vs
  time is 0.93 for TPOT and −0.92 for goodput over the 38 regime-(a) rounds; it is 0.87 and −0.85 within the
  extension alone.
- 38 fresh servers did not reset it.
- Restarting the client and runner process did not reset it either (00:12 after the pause, and 01:04).
- The regime-(b) rounds on one server sit on the same line. Within (b), TPOT vs round index gives ρ 0.33
  (p 0.34), and apart from the three rounds that overlap desktop GPU use it is flat at 20.8–21.0 ms.
- On top of the creep there are two short dips: b:r07 and b:r08, at 23:21–23:32.

**Per candidate:**
- **Thermal: no.**
  - Mean GPU temperature 61–63 °C per round, max 68 °C.
  - ρ vs TPOT within the extension: −0.05.
  - Throttle reasons in all telemetry samples are only 0x400. That bit is constant and is also set at idle; no
    thermal or power-cap bit was ever set.
- **GPU clock and power: not enough.**
  - Mean SM clock drifts 2741 → ~2700 MHz (−1.5 %; ρ −0.43 vs TPOT). The memory clock is flat.
  - −1.5 % of clock cannot produce +4 % TPOT plus a doubled TTFT. Power is flat at 246–256 W.
- **WSL2 memory and page cache: cannot be separated from time.**
  - MemFree falls 14.07 → 13.77 GB and page cache rises 8.93 → 9.09 GB. Both move exactly as monotonically as the
    clock (ρ ±0.87 within the extension, the same as time).
  - MemAvailable is flat (ρ −0.16, p 0.39), and swap was never touched. A 300 MB shift on a 24 GB VM is not a
    plausible mechanism, but this night cannot exclude it.
- **Server state: no.** It drifts with fresh servers. The long-lived server does not drift faster, and at the same
  time of night (a) ≈ (b).
- **Background load: causes the dips, not the trend.**
  - The dips: b:r07 and b:r08 coincide with Windows `dwm` GPU use of 1.8–1.9 %. Attainment at 19.14 was 0.39 and
    0.38, against 0.80–0.85 for the neighbouring rounds, and TPOT was 21.1 and 23.1 ms. b:r09 also saw dwm
    (0.9 %) and the Windows `claude` process (0.8 %).
  - No trend from the desktop:
    - from 00:12 to the end, the Windows GPU-engine counters show no foreign GPU process;
    - foreign GPU memory fell (2750 → 2140 MiB);
    - Windows CPU % and CPU performance % are flat (ρ ≈ 0).
  - Windows available memory correlates within the extension (ρ −0.86) but not over all regime-(a) rounds (ρ 0.00).
    It jumped from 6.4 to 8.4 GB at 01:04, and TPOT did not reset.

**What is left (indicative only):**
- While each decode step got slower, two things went down slightly:
  - mean GPU utilization during probes, 89.5 → 88.5 %;
  - engine-process CPU, 1.049 → 1.035 cores at 17.01.
- At a fixed request rate that suggests the added time is spent with both the GPU and the engine process waiting,
  on the host↔GPU path (WSL2 GPU paravirtualization, VM or driver state), not in slower compute.
- This is not shown. The discriminating test is a `wsl --shutdown` or a reboot between rounds, which is the
  owner's call ("Needs the author").

**Relation to night 2:** night 2 lost up to 8 % on base at higher rates, with non-monotone slow rounds (01:14–01:38).
Tonight shows the same two ingredients at a smaller scale:
- a slow creep that no restart below the VM resets;
- short dips that coincide with desktop GPU use.
The engine guard cannot see that desktop use while our engine holds the GPU at ~90 %. Night 2's size is not
reproduced. For comparisons this keeps C-series practice: interleave configurations within a round and compare
ratios within a round. Absolute goodput across hours carries a ~1 %, and above-knee attainment a ~30 %, time-of-night
term on this box.

## Goal 1b: NVML energy

**Implementation:**
- Behind `bench.matrix --nvml-energy`, off by default. It writes a separate `energy` key in each probe summary, and
  nothing in goodput reads it. tests/test_energy.py checks that with the flag off the summary is unchanged.
- `nvmlDeviceGetTotalEnergyConsumption` (mJ since driver load) is read once before and once after each
  measurement window.
- A 50 ms `nvmlDeviceGetPowerUsage` integral over the same window gives a second source.

**Window:**
- Open-loop probes: the whole `run_plan` call (60 s dispatch including the 15 s warm-up, plus drain), measured at
  62.3–66.0 s.
- Closed-loop probes: 60 s including 10 s warm, measured at 60.4–63.9 s.

**Counter resolution and a WSL2 quirk:**
- When polled, the counter updates every ~104–105 ms (two idle checks, 17:30 and 22:09). The smallest increment
  seen was 4.2–5.4 J while polled every 2 ms.
- Its rate is **inflated by frequent reads** on this WSL2 driver (621.24). Read twice over 15 s it gives
  16.5–17.7 W against power.draw 17.3–18.1 W. Polled every 0.25 s it gives 20–23 W; every 50 ms, 32–45 W; every
  2 ms, 75–77 W, while power.draw stays at 17–19 W.
- The meter therefore never polls the counter: two reads per window. The 2 s telemetry sidecar is within the
  range where reads add no bias (checked at 1 s).
- Boundary error: each read can be up to one update period stale. That is ≤ 2 × 0.105 s × ~250 W ≈ 50 J, or
  ≤ 0.35 % of a ~15 kJ window.

**Definitions:**
- J per output token = window energy ÷ completion tokens of all successful requests in the window.
- J per request = window energy ÷ successful requests.
- Mean power = window energy ÷ window length.
- The table also gives power-integral figures, and a "net" J per token after subtracting idle power × window.
  Idle power comes from a 3–4.5 s window just before each probe; it ranges 21–71 W because the GPU is still
  leaving its loaded power state, so treat net J per token as indicative only.

**Open-loop probes: all 48 rounds (240 probes), by offered rate.** Each row is the mean of 48 probes.

| rate req/s | n probes | window s | counter J | power-integral J | counter ÷ power | mean power W | J / output token (counter) | J / token (power) | net J / token (power − idle) | J / request (counter) | idle W |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 17.01 | 48 | 62.3 | 14690 | 15569 | 0.944 | 235.7 | 0.115 | 0.122 | 0.100 | 14.7 | 45.4 |
| 17.69 | 48 | 62.5 | 15090 | 15984 | 0.944 | 241.5 | 0.113 | 0.120 | 0.108 | 14.5 | 25.3 |
| 18.40 | 48 | 62.5 | 15195 | 16094 | 0.944 | 243.1 | 0.110 | 0.116 | 0.104 | 14.0 | 27.1 |
| 19.14 | 48 | 63.7 | 15576 | 16497 | 0.944 | 244.6 | 0.107 | 0.113 | 0.102 | 13.7 | 26.9 |
| 19.90 | 48 | 65.1 | 15927 | 16875 | 0.944 | 244.5 | 0.106 | 0.112 | 0.101 | 13.5 | 25.3 |

**Closed-loop sweep of the reference cell:**
- It ran on the regime-(b) server right after its 10 rounds, 23:44–23:47 PST.
- Concurrency: low = 4, medium = 16, saturated = 64 (= max_batch_size).
- req/s and tok/s are post-warm-up throughput.
- J figures, and the tokens and requests they are divided by, cover the whole window including the 10 s warm-up.
- The Windows counters show chrome at 2.3 % 3D for one 17 s sample during the c=4 probe. The guard did not trip.

| concurrency | window s | req/s | output tok/s | counter J | power-integral J | mean power W (counter) | J / output token (counter) | J / token (power) | net J / token | J / request (counter) | idle W |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 60.4 | 3.92 | 502 | 11535 | 12160 | 190.8 | 0.375 | 0.396 | 0.353 | 48.1 | 21.6 |
| 16 | 61.7 | 10.50 | 1344 | 13629 | 14387 | 220.9 | 0.163 | 0.172 | 0.120 | 20.9 | 70.6 |
| 64 | 63.9 | 18.64 | 2386 | 15619 | 16475 | 244.5 | 0.101 | 0.106 | 0.077 | 12.9 | 70.5 |

**Reading:**
- The two NVML sources differ by a constant ratio: counter ÷ power integral = 0.936–0.955 over all 240 open-loop
  probes (0.944 mean), and 0.947–0.949 in the sweep.
- Which one is closer to the truth needs an external meter (see "Needs the author").
- J per token falls with load. In the closed loop it goes from 0.375 at concurrency 4 to 0.163 at 16 and 0.101 at
  64, a 3.7× range, while mean power rises only from 191 to 245 W.
- In the open-loop grid, between 17 and 20 req/s near the knee, it moves 0.115 → 0.106 J/token.

## Goal 2: what the published "vLLM baseline" loads

Smoke level only; nothing was benchmarked. Each system has its own venv. The notes, with path:line citations,
verbatim errors and the commands run, are in `docs/goal2/{slora,punica,dlora}.md`. I spot-checked the key lines
against the clones (S-LoRA `benchmarks/launch_server.py:87-104`, Punica `benchmarks/bench_textgen_lora.py:514`
and `:537-541`, dLoRA `vllm/worker/worker.py:98-106` and `:598-603`).

| system (commit) | status | exact reason | what the "vLLM baseline" loads |
|---|---|---|---|
| S-LoRA (`c1ddf48`) | **reached run** | `launch_server.py --backend vllm-packed` with vLLM 0.2.7 / torch 2.1.2+cu121 started its vLLM API servers. Each printed its engine config (`model='huggyllama/llama-7b', dtype=float16, max_seq_len=2048, tp=1`), then died before loading weights: `CUDA error: no kernel image is available` (torch supports up to sm_90; this card is sm_120) | m identical copies of the plain base model (`huggyllama/llama-7b`, or `-13b` for S3) in fp16, `--gpu-memory-utilization` (0.95 or 0.92)/m, `--swap-space 0`. **No adapter weights, merged or otherwise.** Adapter names only route requests to ports. The vLLM version is pinned nowhere (0.2.x inferred) |
| Punica (`591b598`) | **reached run** | `benchmarks.bench_textgen_lora --system vllm_backbone` with vllm 0.2.1.post1 / torch 2.0.1+cu117. The model repo it names (`decapoda-research/llama-13b-hf`) is deleted from the Hub, so the agent supplied a reconstructed config.json stand-in to get past it. vLLM then loaded the config and tokenizer and hung on the GPU: sm_120 not supported (torch up to sm_86), `no kernel image`; killed by `timeout 300` | **Random weights** (`load_format="dummy"`), fp16, with model shape overridden by a config hack. **No LoRA at all.** One base model, and it only batches requests that share an adapter index (one adapter at a time, switching free). `--lora-rank` is unused. vLLM 0.2.1 defaults; the script caps batch size at 32 in the sweep. No pinned version |
| dLoRA (`75f1c43`) | **failed to build** | pinned stack (py3.9, torch 2.1.0+cu121, CUDA 12.1 nvcc): `nvcc fatal : Unsupported gpu architecture 'compute_120'`. The pinned torch also cannot run any kernel here (`no kernel image`). The baseline never launched, so this row is code-read | Its "vLLM" is `--exec-type 1` (REPLICATED) in the authors' **fork of vLLM 0.1.4**, not stock vLLM. `NousResearch/Llama-2-{7,13,70}b-hf` with `--use-dummy-weights`. Every "LoRA model" is a **separate full copy of the base model** with its own random weights. 4 copies are kept on GPU for "7b", otherwise 2 (hard-coded, "only works for 80GB GPU"). The rest are swapped whole CPU↔GPU (LRU). `max_num_seqs=16`, `max_num_batched_tokens=4096`, `--swap-space 16`. The exec-type-1 = vLLM mapping comes from README order plus mode names, not from one line that says so |

**What this means for the baselines claim (evidence level):**
- In all three artifacts the "vLLM baseline" serves **no trained adapter**:
  - S-LoRA: base model copies;
  - Punica: random base weights, one adapter at a time with free switching;
  - dLoRA: random full-model replicas, swapped whole.
- Each is a different stand-in for "vLLM without multi-LoRA". None of the three can be rerun on this box:
  - every pinned torch predates sm_120;
  - Punica's model repo is gone;
  - dLoRA needs its own fork and an unpinned PEFT-Dist submodule.

## Needs the author

1. **The desktop was in use during the GPU window.**
   - 23:21–23:33: dwm at 1–2 %, which made the b:r07 and b:r08 dips.
   - 23:44–00:04: chrome at up to ~18 %. It tripped the a05 pre-launch guard at 23:48 (handled by C43 retry) and
     caused a persistent-utilization pause from 00:00 to 00:12. The chain resumed on its own.
   - b:r09: the Windows `claude` process at 0.8 %.
   - All reported rounds are valid, but during load our guard cannot see foreign use below about 5 % (the GPU is
     already at ~90 %). Only the Windows counters caught it. If night 2's slow rounds had desktop use, nothing then
     would have shown it.
2. **The slow creep needs a VM-level test.** About +0.9 %/h in TPOT, −0.3 above-knee attainment over 7 h, with no
   reset from server or client restarts. Next step: `wsl --shutdown` (or a reboot) between rounds at 03:00 on a
   future night, to see whether it resets. That kills this environment, so it is your call and was not done.
3. **Energy ground truth.** The two NVML sources differ by a constant 5 % (counter ÷ power integral = 0.936–0.955
   over 240 probes). Only an external meter (wall or PCIe/12VHPWR) can say which is right. This matters before the
   energy study.
4. **WSL2 counter quirk.** On driver 621.24 under WSL2, `nvmlDeviceGetTotalEnergyConsumption` is inflated by
   frequent reads (up to ~4× when polled every 2 ms). Any energy tool that polls the counter on this box is wrong.
   It is worth checking on native Linux, or reporting to NVIDIA. That is your decision; nothing was filed.
5. **Goal 2, Punica:** the model repo it names (`decapoda-research/llama-13b-hf`) is deleted from the Hub. To get the
   script past config loading, the subagent built a reconstructed stand-in config.json. It is not the authors'
   file, though the baseline uses random weights anyway.
6. **Goal 2, dLoRA:** "exec-type 1 = their vLLM baseline" is inferred from the README order and mode names. No line
   says so, so a check against the paper is needed.
7. **Goal 2, all three:**
   - None can run on sm_120 with its pinned torch.
   - Rerunning their baselines would need an older GPU (≤ sm_90), or porting to a current torch, which changes the
     artifact.
   - S-LoRA's A100 numbers cannot be regenerated here.
8. **Side effects of Goal 2:**
   - The S-LoRA subagent created `~/.cache/huggingface/hub/version.txt`, plus cache dirs for the decapoda and
     hf-internal-testing configs. Small, outside the repo, left in place (never delete).
   - `third_party/goal2/` (~15 GB, git-ignored) holds the clones and venvs. Delete it if you want the space back.

## Files

- Harness:
  - `bench/energy.py` and `bench/matrix.py` (`--nvml-energy`, `rounds`, `snapshot_cmd`);
  - `scripts/nightrun/` (telemetry.py, wincounters.ps1, snapshot.sh, nvml_counter_check.py);
  - `scripts/run_nightrun.sh`;
  - `tests/test_energy.py`.
- Matrices: `matrices/nightrun-drift.yaml`, `matrices/nightrun-ext.yaml` and their events files.
- Results:
  - `results/2026112[8]T*_vllm_nightrun-{drift,ext}-*/`;
  - `results/nightrun-2026-11-27/`: telemetry, wincounters, snapshots, counter checks, report.md, rounds.json.
- Logs (git-ignored): `logs/nightrun_core.log`, `logs/nightrun_ext.log`.
- Goal 2: `docs/goal2/*.md`. The clones and venvs (15 GB) stay in git-ignored `third_party/goal2/`.
