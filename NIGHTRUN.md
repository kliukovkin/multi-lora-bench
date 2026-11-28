# NIGHTRUN.md: night run 2026-11-27 → 28 (branch `nightrun-2026-11-27`)

Stage 0 only: RTX 5080 16 GB under WSL2, shared with the owner's Windows desktop. **None of these numbers go into the
paper.** Setup as night 2: vLLM 0.34.0, Qwen3-1.7B, r16 adapters, 12 GiB equal_knob budget. main, PILOT.md and
PILOT2.md are not touched. Nothing was filed or sent anywhere. Design and harness decisions: docs/DECISIONS.md C47
and C48.

## Bottom line

- **Drift: a dominant explanation, quantitatively consistent (a residual is not excluded).**
  - The WSL2 guest clock (`tsc`) ran **~5–6 % fast at 22:00, rising to ~6.5–7 % by 05:00** (two estimates). All pacing and latencies
    use it, so the real load was x % above nominal and the SLOs were x % tighter.
  - That growth accounts for most of the "drift": nominal goodput fell 18.64 → 18.46, attainment at 19.14 fell
    0.82 → 0.56 and TPOT rose 4 %. Clock-corrected goodput is 19.65–19.76 real req/s by hour (first order, still
    +0.4 % over the night), against 19.69–19.73 measured once the clock was right.
  - Windows' NTP sync at 05:32 fixed the clock. Details: Verdict, C50–C52.
  - Thermal, WSL2 memory and page cache, server state and background load are not the cause. Desktop GPU use
    coincides with two short dips (b:r07, b:r08).
  - **Every absolute number from this box may carry an unknown clock error** ("Needs the author" 2).
- **Energy:**
  - Counter J/token, which does not depend on the clock: 0.11 at the knee in open loop; 0.375 / 0.163 / 0.101 at
    concurrency 4 / 16 / 64 in closed loop.
  - The apparent 5 % gap between the two NVML sources was the clock. With the clock fixed they agree within ~1 %.
  - On WSL2 the counter must not be polled fast: reads inflate it.
- **Goal 2:**
  - S-LoRA reached run, up to its first CUDA op.
  - Punica reached run, with a stand-in config, then hung.
  - dLoRA failed to build.
  - In none of the three does the "vLLM baseline" serve a trained adapter.

## What ran

| block | PST | what | outcome |
|---|---|---|---|
| Goal 1 + 1b core | 22:09–00:37 | `matrices/nightrun-drift.yaml`, order a01–a04, b (10 rounds + closed-loop sweep), a05–a08 | 18 rounds, all valid; 1 utilization pause (00:00–00:12, see below) |
| Goal 2 | 00:40–00:53 | S-LoRA, Punica, dLoRA baseline smoke tests in separate venvs (`third_party/goal2/`, git-ignored) | see Goal 2 |
| Goal 1 extension (C48) | 01:02–05:10 | `matrices/nightrun-ext.yaml`, fresh-server rounds x01… | 30 rounds x01–x30, 01:06–05:10, all valid. No foreign GPU process, no guard trip. Goodput 18.45–18.54, drifting down; attainment at 19.14 0.78 → 0.56 (see the hourly table). The 30 cells finished at 05:10 and no further GPU work was started (C49) |
| C50 sidecar test | 05:21–05:47 | `matrices/nightrun-sidecar-y0{1,2,3}.yaml`: one round each with the 2 s telemetry sidecar off / on / off | 3 rounds, valid. Exposed the 05:32 speed-up and the guest clock error |
| C51 | 05:47–05:56 | `matrices/nightrun-post.yaml` z01 (old grid, sidecars on) | z01 valid, above the grid (≥ 19.90). z02 was interrupted at 05:56 when switching to C52; its partial dir is kept |
| C52 | 05:57–06:39 | `matrices/nightrun-post2.yaml` w01…: grid recentred at 19.6 (18.12–21.20), sidecars on | 5 rounds w01–w05, all valid: goodput 19.69–19.73, clock error ≈ 0 (no wall steps; NVML ratio 1.003–1.006) |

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
- `wincounters.jsonl`, every ~18 s, median 17.7 (Windows host):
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

Telemetry columns are means over the round's probe windows (load only). TPOT p50 is at the lowest rate, 17.01, where queueing is least. It is a decode-speed proxy at a fixed load, not pure
per-token compute, because TPOT depends on batch size: it is ~21 ms here and ~25 ms at 18.40 and above.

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

**Dominant explanation: the WSL2 guest clock.** It ran ~5–7 % fast against real time all night. Most of the slow "drift" is that
error growing. Thermal, WSL2 memory or page cache, server state and background load are not the cause, though
desktop GPU use coincides with two short dips. The drift reproduces only as a measurement artefact. Corrected for
the clock, the reference cell shows no downward drift: corrected goodput is within ±0.5 % and matches the rounds
with a correct clock. A small residual is not excluded (see the caveats below). Details are in C52.

**How it was found** (05:20–06:00, after the red-team pass; C50–C52):
1. **A test of the energy sidecar (C50).**
   - Three rounds, y01–y03, with the 2 s telemetry sidecar off, on, then off, to see whether its counter reads
     bias the energy figures.
   - The NVML counter ÷ power-integral ratio rose 0.941 → 0.982 → 1.007, regardless of the sidecar.
   - In the same 25 min the cell got much faster, with no change on our side:
     - TPOT p50 at 17.01: 21.67 → 18.37 → 18.16 ms;
     - goodput 18.48 → 19.24 → ≥ 19.90 (above the grid).
2. **Windows' event log** shows an NTP sync at **05:32:02** that stepped the host clock back 1.32 s. The last
   slow probe started at 05:28:55, and the first fast one at 05:32:36.
3. **The guest wall clock was stepped back about every 30 s all night.** The 2 s telemetry intervals read
   ~0.3 s instead of 2.0 s, and journald logged "Time jumped backwards" throughout. Adding up the steps per hour
   gives how fast the guest clock ran (table below).
   - After 05:32 the steps shrank (−0.6 s per 30 s). Since 05:48 there are none.
   - At 05:56 the guest `time.monotonic` agrees with the Windows clock to 0.003 % over 150 s.
4. **The NVML ratio is an independent clock check.** The counter is integrated by the GPU. The power integral
   multiplies NVML power samples by guest `time.monotonic` intervals. So counter ÷ integral = real time ÷ guest
   time.
   - Per round, this estimate and the telemetry-step estimate correlate at r = 0.94, but much of that is the shared
     time trend; detrended it is r = 0.46. The NVML estimate is 0.4 points lower on average.
   - With the clock fixed the ratio is 1.003–1.007, not 1.000. So the NVML estimate has a ~0.4–0.7 % offset of
     its own, the same size as the gap between the two estimates.
   - With the clock fixed, the ratio is 1.00–1.01 (y03, z01, w-rounds).

**Why it looks like drift:**
- `time.monotonic` paces the open-loop sends and times every latency.
- With the guest clock x % fast, "17.01 req/s" really offered 17.01 × (1 + x) req/s.
- Every latency was also read x % long, so the 1 s TTFT and 50 ms TPOT SLOs were x % tighter in real time.
- x grew by about 1.4 points over the night (steps 5.6 → 7.0 %, NVML 5.2 → 6.7 %), so the same nominal cell got
  slightly harder every hour.

**Clock error and clock-corrected goodput by hour** (rounds b:r07–r09 with desktop GPU use excluded):

| hour PST | rounds | guest clock fast by (telemetry steps) | same, from NVML ratio | goodput, nominal | goodput × (1 + x steps), real req/s |
|---|---|---|---|---|---|
| 22:00 | 7 | 5.62 % | 5.17 % | 18.64 | 19.69 |
| 23:00 | 5 | 5.63 % | 5.33 % | 18.60 | 19.65 |
| 00:00 | 3 | 6.09 % | 5.67 % | 18.54 | 19.66 |
| 01:00 | 7 | 6.34 % | 5.94 % | 18.50 | 19.67 |
| 02:00 | 7 | 6.60 % | 6.23 % | 18.49 | 19.71 |
| 03:00 | 8 | 6.89 % | 6.42 % | 18.47 | 19.74 |
| 04:00 | 7 | 6.97 % | 6.51 % | 18.46 | 19.75 |
| 05:00 | 1 | 7.02 % | 6.65 % | 18.46 | 19.76 |

- To first order (real rate = nominal × (1 + x steps)), goodput is **19.65–19.76 real req/s by hour**, with no
  downward trend.
  - Per round it is 19.51–19.85 (sd 0.060; dips excluded, `results/nightrun-2026-11-27/clock.md`).
  - It rises +0.4 % over the night. That could be over-correction, since the NVML estimate is 0.4 points lower,
    or a small real effect.
  - Spearman ρ vs time is +0.27, against −0.92 nominal.
- This first-order view keeps the fast-clock SLOs, which are x % tighter in real terms.
**With the clock fixed (y03, z01, w01–w05; 05:41–06:39):**
- The w rounds measured the cell directly, on a grid recentred at 19.6:
  - goodput 19.69–19.73 req/s, all five crossings ok;
  - CIs within 19.65–20.24.
- That agrees with the first-order corrected night values (19.65–19.76) to within ±0.4 %. The first-order view
  corrects the rate only. The night's SLOs were also ~6 % tighter in real time. That effect is not modelled,
  and it would push the corrected night values down. So the close match suggests the rate term dominates.
- Speculative: night 2's 18.58 for this cell (`native-n20-z1.2-recentred`) matches tonight's nominal 18.6 at
  x ≈ 5–6 %. So it
  is consistent with a ~5 % fast clock on night 2 as well; it is not proof.

| round | start PST | clock x (steps / NVML) | goodput [95 % CI] | TPOT p50 @ lowest rate ms | grid |
|---|---|---|---|---|---|
| y01 | 05:24 | — / 6.3 % | 18.48 [18.44–18.75] | 21.67 | 17.01–19.90 |
| y02 | 05:32 | 2.3 % / 1.8 % | 19.24 [19.19–19.52] | 18.37 | 17.01–19.90 |
| y03 | 05:41 | — / −0.7 % | ≥ 19.90 (above grid) | 18.16 | 17.01–19.90 |
| z01 | 05:50 | 0.0 % / −0.4 % | ≥ 19.90 (846/1000 boot above grid) | 17.94 | 17.01–19.90 |
| w01 | 05:59 | 0.0 % / −0.4 % | 19.69 [19.65–19.91] | 20.06 | 18.12–21.20 |
| w02 | 06:07 | 0.0 % / −0.3 % | 19.69 [19.65–19.91] | 20.00 | 18.12–21.20 |
| w03 | 06:16 | 0.0 % / −0.4 % | 19.72 [19.66–20.07] | 20.09 | 18.12–21.20 |
| w04 | 06:24 | 0.0 % / −0.6 % | 19.71 [19.65–20.01] | 20.00 | 18.12–21.20 |
| w05 | 06:33 | 0.0 % / −0.4 % | 19.73 [19.66–20.24] | 20.00 | 18.12–21.20 |

- y01 and y03 ran without the telemetry sidecar, so they have no step estimate.
- The w rounds' TPOT is at 18.12 req/s, not 17.01.
- Over the 40 min of w rounds, goodput moves +0.2 %.

**What this does to the earlier candidates:**
- None of them is needed.
  - Thermal, clocks and power were flat or only weakly correlated.
  - Server and client restarts could not reset a VM clock, and they did not.
  - WSL2 MemFree and page cache, Windows available memory and the slow TPOT creep simply moved with time, and
    time is now the clock error.
- **The b:r07/b:r08 dips:**
  - They are temporally coincident with desktop `dwm` use.
  - They also coincide with two Windows session-state transitions (Kernel-Power event 566, at 23:23:17 and
    23:33:18).
  - The clock error is the same in those rounds as in their neighbours (5.15–5.25 % from telemetry steps), so
    the dips are a separate,
    desktop-side effect. The mechanism is unverified.

**Caveats (second red-team pass):**
- **The night-time evidence that `time.monotonic` ran fast is inferred.**
  - The telemetry steps are wall-clock (CLOCK_REALTIME) steps. They would also appear with a correct monotonic
    clock and a drifting realtime offset.
  - The direct check of monotonic against host time was made only after the fix (05:56).
  - The NVML ratio supports monotonic being fast during the night. That argument assumes the counter-vs-power.draw
    calibration did not change with GPU state, and it carries the 0.4–0.7 % offset noted above.
  - The load generator paces and times everything with `time.perf_counter()`, which is CLOCK_MONOTONIC
    (`bench/loadgen/runner.py`, `closed.py`). So a fast monotonic clock affects every probe.
- **Quantitative check, using the fixed-clock TPOT-vs-rate slope (~1.9–2.7 ms per req/s in z01 and w01):**
  - The rate term plus the clock term predict the 05:32 TPOT drop (21.67 → 18.16 ms) to within ~0.4 ms.
  - They predict a01's 20.67 ms as ~20.6 ms.
  - They predict only ~+3.6–3.9 % of the night's +5.2 % TPOT rise. About 1.3 points are unexplained.
- **The b:r07/b:r08 dips are not explained by the clock.**
- **The first version of `nightrun_clock.py` had the wrong denominator** in the step estimate (2N − step instead
  of 2N + step). It understated x by about x², and the red team found it. The figures here are from the fixed
  script.

**Relation to night 2:**
- Speculative: night 2's up-to-8 % swings (PILOT2.md caveats) could be the same mechanism, a guest clock error that changes
  during the night.
- Night 2 recorded no host timestamps, so this cannot be checked.
- Unless the clock was checked, every absolute rate and latency from this box is in guest seconds (see "Needs the
  author").

### First reading (before the clock finding; kept for the record)

Written at 05:15, before C50–C52. Its per-candidate results still stand. Its conclusion, "no variable could be
separated from time", is superseded: time was the clock error.

**The drift reproduces in kind but not in size. No measured variable could be separated from time.** Some covary with it: WSL2 MemFree and page cache strongly, SM clock and power weakly (ρ −0.4 to −0.5). Partial Spearman given time is about 0 for all of them, for example SM clock −0.00 and MemFree −0.11 (red-team recomputation).

**Size:**
- **Goodput (the 95 % crossing) barely moves.** First against last quarter of the 38 regime-(a) rounds:
  18.59 → 18.46 (−0.7 %). All 48 rounds lie within 18.34–18.77 (spread 2.3 %). That is nowhere near night 2's 8 %.
- **The crossing lies between the 18.40 and 19.14 grid points**, and attainment at 18.40 stays ≥ 0.98 in every
  round without desktop load. So it is insensitive to this kind of drift (C49).
- **Just above the knee, the drift is large** (first against last quarter of the regime-(a) rounds):
  - attainment at 19.14 falls 0.82 → 0.56 (−0.26 absolute, −32 % relative);
  - TPOT p50 at 17.01 rises 20.9 → 21.8 ms (+4 %);
  - TTFT p50 at 18.40 roughly doubles, 124 → ~290 ms.

**Time of night (all 48 rounds, binned by start hour).** The 23:00 row includes the three rounds with desktop GPU use (b:r07–r09). Without them, its 5 rounds give goodput 18.60, attainment at 19.14 0.843 and TPOT 20.89 ms:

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
- **The creep is not linear.** Linear fits of TPOT p50:
  - 0.18 ms/h over the regime-(a) rounds (0.9 %/h), and 0.14 ms/h over all 48 rounds;
  - by extension block: x01–x10 0.10, x11–x20 0.27, x21–x30 0.09 ms/h.
  - It rises mostly before ~03:00 and is flat at 21.7–21.8 ms after that.
- **There are also two steps:** a04 → b:r01 (20.68 → 20.92 ms in 8 min, onto the long-lived server), and a08 →
  x01 (21.12 → 21.33 ms, across the Goal 2 gap and the 01:04 restart).
- **Spearman ρ vs time** is 0.93 for TPOT and −0.92 for goodput over the 38 regime-(a) rounds, and 0.87 and −0.85
  within the extension alone.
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
- **GPU clock and power: weakly correlated, too small to explain it.**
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
  - The dips: b:r07 and b:r08 are **temporally coincident** with Windows `dwm` 3D use of 0.5–2.1 %.
    - It shows in b:r07's 17.69, 18.40 and 19.14 probes and in all of r08, but not in b:r07's 17.01 and 19.90
      probes or in b:r10.
    - The Windows counters sample only every ~18 s (median 17.7), so 3–4 samples per probe.
    - How 1–2 % of desktop GPU use would cut attainment this much is unverified (no control was run). dwm may stand
      in for other desktop activity.
    - Effect sizes: attainment at 19.14 was 0.39 and 0.38, against 0.80–0.85 for the neighbouring rounds, and
      TPOT was 21.1 and 23.1 ms.
    - b:r09 also saw dwm (0.9 %) and the Windows `claude` process (0.8 %).
  - No trend from the desktop:
    - from 00:12 to the end, the Windows GPU-engine counters show no desktop application on the GPU. The only
      non-VM entries are 17 samples of `System` (pid 4) copy-engine use, ≤ 3.7 %. Possibly our own VM's DMA; none
      fall inside a probe window.
    - The Windows counters have a gap 00:37–01:04 (Goal 2);
    - foreign GPU memory fell (2750 → 2140 MiB, from the guard's pre-launch estimate in each probe summary);
    - Windows CPU % and CPU performance % are flat (ρ ≈ 0).
  - Windows available memory correlates within the extension (ρ −0.86) but not over all regime-(a) rounds (ρ 0.00).
    It jumped from 6.4 to 8.4 GB at 01:04, and TPOT did not reset.

**What is left (indicative only):**
- While each decode step got slower, two things went down slightly. First 9 against last 9 regime-(a) rounds:
  - mean GPU utilization during probes 89.2 → 88.6 % (round-to-round SD 0.58);
  - engine-process CPU 1.046 → 1.036 cores at 17.01 (SD 0.007).
- Both changes are close to the noise floor.
- **Speculation:** at a fixed request rate that would suggest the added time is spent with both the GPU and the engine process waiting,
  on the host↔GPU path (WSL2 GPU paravirtualization, VM or driver state), not in slower compute.
- This is not shown. The discriminating test is a `wsl --shutdown` or a reboot between rounds, which is the
  owner's call ("Needs the author").

**Relation to night 2:** night 2 lost up to 8 % on base at higher rates, with non-monotone slow rounds (01:14–01:38).
Tonight shows the same two ingredients at a smaller scale:
- a slow creep that no restart below the VM resets;
- short dips that coincide with desktop GPU use.
The engine guard cannot see that desktop use while our engine holds the GPU at ~90 %. Night 2's size is not
reproduced. For comparisons this keeps C-series practice: interleave configurations within a round and compare
ratios within a round. On this box, absolute goodput across hours carries a ~1 % time-of-night term, and attainment at 19.14 about
−0.26 absolute (−32 %).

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
- When polled, the counter updates every 103.8 / 105.5 / 106.9 ms (medians of the idle checks at 17:30, 22:09 and
  01:02; core min/max 95/115 ms). Those are guest-clock times, so at the clock error then (x ≈ 5 %) the real period
  is ≈ 100 ms.
- The smallest increment seen was 4.2–5.4 J, while polled every 2 ms, which is the inflating regime. The quantum
  without polling is unknown.
- Its rate is **inflated by frequent reads** on this WSL2 driver (621.24). Read twice over 15 s it gives
  16.5–17.7 W against power.draw 17.3–18.1 W. Polled every 0.25 s it gives 20–23 W; every 50 ms, 32–45 W; every
  2 ms, 75–77 W, while power.draw stays at 17–19 W.
- The meter therefore never polls the counter: two reads per window.
- The 2 s telemetry sidecar did read it during every probe. C50 bounds that effect to ≤ ~1 % (see Reading).
- The unpolled "counter < power.draw" gap at idle (16.5 vs 17.4 W) is itself largely clock error: counter W
  divides by guest time.
- Boundary error: each read can be up to one update period stale. That is ≤ 2 × 0.105 s × ~250 W ≈ 50 J, or
  ≤ 0.35 % of a ~15 kJ window.

**Definitions:**
- J per output token = window energy ÷ completion tokens of all successful requests in the window.
- J per request = window energy ÷ successful requests.
- Mean power = window energy ÷ window length.
- The table also gives power-integral figures, and a "net" J per token after subtracting idle power × window.
  Idle power comes from a 3–4.5 s window just before each probe; it ranges 21–71 W because the GPU is still
  leaving its loaded power state, so treat net J per token as indicative only.

**Open-loop probes: all 48 rounds (240 probes), by offered rate.** Each row is the mean of 48 probes. Per-probe
energy is in each probe summary (`energy` key). Over the night, J/token at 18.40 moves only
0.1102 → 0.1093 (first 8 against last 8 regime-(a) rounds, −1 %). Counter mean power at 19.14 moves 246 → 243 W.

| rate req/s | n probes | window s | counter J | power-integral J | counter ÷ power | mean power W | J / output token (counter) | J / token (power) | net J / token (power − idle) | J / request (counter) | idle W |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 17.01 | 48 | 62.3 | 14690 | 15569 | 0.944 | 235.7 | 0.115 | 0.122 | 0.100 | 14.7 | 45.4 |
| 17.69 | 48 | 62.5 | 15090 | 15984 | 0.944 | 241.5 | 0.113 | 0.120 | 0.108 | 14.5 | 25.3 |
| 18.40 | 48 | 62.5 | 15195 | 16094 | 0.944 | 243.1 | 0.110 | 0.116 | 0.104 | 14.0 | 27.1 |
| 19.14 | 48 | 63.7 | 15576 | 16497 | 0.944 | 244.6 | 0.107 | 0.113 | 0.102 | 13.7 | 26.9 |
| 19.90 | 48 | 65.1 | 15927 | 16875 | 0.944 | 244.5 | 0.106 | 0.112 | 0.101 | 13.5 | 25.3 |

**Closed-loop sweep of the reference cell:**
- It ran on the regime-(b) server right after its 10 rounds, 23:44–23:47 PST.
- **One probe per level (n = 1), no CI.**
- Concurrency: low = 4, medium = 16, saturated = 64 (= max_batch_size).
- The idle baseline before c=16 and c=64 (70.6 W) was taken while the GPU was still leaving its loaded state, so
  the net J/token column is **not comparable across levels**. Use the gross columns.
- req/s and tok/s are post-warm-up throughput.
- J figures, and the tokens and requests they are divided by, cover the whole window including the 10 s warm-up.
- The Windows counters show chrome at 2.3 % 3D for one ~18 s sample during the c=4 probe. The guard did not trip.

| concurrency | window s | req/s | output tok/s | counter J | power-integral J | mean power W (counter) | J / output token (counter) | J / token (power) | net J / token | J / request (counter) | idle W |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 60.4 | 3.92 | 502 | 11535 | 12160 | 190.8 | 0.375 | 0.396 | 0.353 | 48.1 | 21.6 |
| 16 | 61.7 | 10.50 | 1344 | 13629 | 14387 | 220.9 | 0.163 | 0.172 | 0.120 | 20.9 | 70.6 |
| 64 | 63.9 | 18.64 | 2386 | 15619 | 16475 | 244.5 | 0.101 | 0.106 | 0.077 | 12.9 | 70.5 |

**Reading:**
- **The two NVML sources differ because of the guest clock, not the meter.**
  - Counter ÷ power integral was 0.936–0.955 over the 240 night probes, falling as the clock error grew.
  - With the clock fixed it is 1.003–1.007 (y03 1.007, z01 1.0045, w01–w05 1.003–1.006).
  - So the counter and power.draw agree within ~1 %. An external meter is still the only ground truth.
- **What is clock-independent:**
  - J per output token and J per request **from the counter**: GPU-integrated energy over a token or request count.
- **What is clock-affected, by the factor 1 + x with x ≈ 5–7 %:**
  - counter mean power, which divides by a guest-time window: understated by x;
  - every power-integral J, which multiplies by guest-time intervals: overstated by x;
  - the real load, which was x % above the nominal rate.
  - Example: the open-loop 18.40 row really ran at ~19.5 req/s and ~258 W.
- **J per token falls with load.**
  - Closed loop: 0.375 J/token at concurrency 4, 0.163 at 16 and 0.101 at 64, a 3.7× range. Mean power rose only
    191 → 245 W (nominal; ×1.05–1.06 real at 23:45).
  - Open-loop grid near the knee: 0.115 → 0.106 J/token from 17 to 20 nominal req/s.
  - Over the night J/token at 18.40 moves 0.1102 → 0.1093. Its real load rose slightly as x grew, so this is not a
    clean drift measure.
- **The sidecar's 2 s counter reads add at most ~1 %.** y02 (sidecar on) sits within 0.01 of the y01/y03 midpoint.
  The idle checks did show polling at 1 s reading +2–8 % over two unpolled reads. Part of that may itself be clock
  error, since those checks also time with guest `time.monotonic`.

## Goal 2: what the published "vLLM baseline" loads

Smoke level only; nothing was benchmarked. Each system has its own venv. The notes, with path:line citations,
verbatim errors and the commands run, are in `docs/goal2/{slora,punica,dlora}.md`. I spot-checked the key lines
against the clones (S-LoRA `benchmarks/launch_server.py:87-104`, Punica `benchmarks/bench_textgen_lora.py:514`
and `:537-541`, dLoRA `vllm/worker/worker.py:98-106` and `:601-606`).

| system (commit) | status | exact reason | what the "vLLM baseline" loads |
|---|---|---|---|
| S-LoRA (`c1ddf48`) | **reached run** (launcher and vLLM servers started, printed their config; died at the first CUDA op, no weights loaded) | `launch_server.py --backend vllm-packed` with vLLM 0.2.7 / torch 2.1.2+cu121 started its vLLM API servers. Each printed its engine config (`model='huggyllama/llama-7b', dtype=float16, max_seq_len=2048, tp=1`), then died before loading weights: `CUDA error: no kernel image is available` (torch supports up to sm_90; this card is sm_120) | m identical copies of the plain base model (`huggyllama/llama-7b`, or `-13b` for S3) in fp16, `--gpu-memory-utilization` (0.95 or 0.92)/m, `--swap-space 0`. **No adapter weights, merged or otherwise.** Adapter names only route requests to ports. The vLLM version is pinned nowhere (0.2.x inferred) |
| Punica (`591b598`) | **reached run, with a stand-in config** (got past config loading only via a reconstructed config.json; then hung, killed at 300 s) | `benchmarks.bench_textgen_lora --system vllm_backbone` with vllm 0.2.1.post1 / torch 2.0.1+cu117. The model repo it names (`decapoda-research/llama-13b-hf`) is deleted from the Hub, so the agent supplied a reconstructed config.json stand-in to get past it. vLLM then got past config and tokenizer loading and the process hung. The hang site is inferred to be the first GPU op, since sm_120 is not supported (torch up to sm_86, `no kernel image`). Killed by `timeout 300` | **Random weights** (`load_format="dummy"`), fp16, with model shape overridden by a config hack. **No LoRA at all.** One base model, and it only batches requests that share an adapter index (one adapter at a time, switching free). `--lora-rank` is unused. vLLM 0.2.1 defaults; the script caps batch size at 32 in the sweep. No pinned version |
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
   - 23:21–23:33: dwm at 0.5–2 %, coincident with the b:r07 and b:r08 dips.
   - 23:44–00:04: chrome at up to ~18 %. It tripped the a05 pre-launch guard at 23:48 (handled by C43 retry) and
     caused a persistent-utilization pause from 00:00 to 00:12. The chain resumed on its own.
   - b:r09: the Windows `claude` process at 0.8 %.
   - All reported rounds are valid, but during load our guard cannot see foreign use below about 5 % (the GPU is
     already at ~90 %). Only the Windows counters caught it. If night 2's slow rounds had desktop use, nothing then
     would have shown it.
2. **Guest clock error (most important).**
   - All night the WSL2 guest clock ran ~5–7 % fast, and absolute rates and latencies are in guest seconds.
   - Windows' NTP sync at 05:32 fixed it. Earlier nights recorded no host time, so their error is unknown and may
     have changed during a night. That is a plausible cause of night 2's 8 % swings.
   - What it affects in PILOT.md and PILOT2.md:
     - absolute goodput (req/s) and latencies may be off by several %;
     - within-round ratios between configurations are unaffected to first order, since every configuration in a
       round shares the same x;
     - comparisons across nights or hours are affected.
   - I changed no earlier file. Suggestions (not done):
     - a per-cell clock check in the harness: host time vs guest `time.monotonic` at cell start and end, flagging
       |x| > 0.5 %;
     - forcing a resync before each night (`w32tm /resync` on Windows needs admin, so it is your call);
     - or pacing from a host-trusted clock.
   - Why the guest TSC ran fast, and why a 1.3 s host NTP step fixed a 6 % rate error, is not understood.
3. **Energy ground truth.**
   - Once the clock is right, the counter and power.draw agree within ~1 %.
   - Only an external meter (wall or PCIe/12VHPWR) can confirm the absolute level. This matters before the energy
     study.
   - The NVML energy ratio is a cheap clock monitor, worth keeping in every probe.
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
  - `scripts/nightrun/run_sidecar_test.sh`, `run_post.sh` and `run_post2.sh` (C50–C52);
  - `tests/test_energy.py`.
- Matrices: `matrices/nightrun-{drift,ext,sidecar-y01,sidecar-y02,sidecar-y03,post,post2}.yaml` and their events files.
- Results:
  - `results/20261128T*_vllm_nightrun-{drift,ext,sidecar,post,post2}-*/`;
  - `results/nightrun-2026-11-27/`:
    - telemetry.jsonl (until 05:10), telemetry_sidecar_y02.jsonl and telemetry_post.jsonl;
    - wincounters(_post).jsonl, snapshots, counter checks;
    - report.md and rounds.json (core plus extension rounds only).
  - `scripts/analysis/nightrun_clock.py` makes the clock tables.
- Logs (git-ignored): `logs/nightrun_{core,ext,sidecar,post,post2}.log`.
- Goal 2: `docs/goal2/*.md`. The clones and venvs (15 GB) stay in git-ignored `third_party/goal2/`.
