## Per-round results (reference cell: native, 20 adapters, Zipf 1.2, 16 slots)

Telemetry columns are means over the round's probe windows (load only).

| round | regime | start PST | goodput req/s [95 % CI] | att @ mid rate | TPOT p50 @ low rate ms | GPU °C (max) | SM MHz | mem MHz | power W | WSL MemFree / cache MiB | CPU busy % | CPU MHz | Win CPU % / perf % | foreign GPU % (max) | throttle |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a01 | a | 22:13 | 18.57 [18.49–19.16] | 0.990 | 20.67 | 61.2 (67) | 2741 | 14570 | 248 | 14073 / 8933 | 5.0 | 4400 | 7.2 / 121 | 0.0 (0.0) | 0x400 |
| a02 | a | 22:21 | 18.68 [18.54–19.18] | 0.995 | 20.66 | 61.5 (67) | 2724 | 14523 | 249 | 13989 / 9027 | 4.9 | 4400 | 7.4 / 122 | 0.0 (0.0) | 0x400 |
| a03 | a | 22:30 | 18.67 [18.53–19.17] | 0.990 | 20.68 | 61.9 (67) | 2743 | 14627 | 251 | 13992 / 9032 | 4.9 | 4400 | 7.1 / 120 | 0.0 (0.0) | 0x400 |
| a04 | a | 22:38 | 18.58 [18.49–19.16] | 0.993 | 20.68 | 61.6 (67) | 2741 | 14568 | 251 | 13982 / 9040 | 4.8 | 4400 | 7.8 / 120 | 0.0 (0.0) | 0x400 |
| b:r01 | b | 22:46 | 18.77 [18.57–19.19] | 0.990 | 20.92 | 61.6 (67) | 2713 | 14482 | 245 | 13964 / 9049 | 4.9 | 4400 | 7.2 / 119 | 0.0 (0.0) | 0x400 |
| b:r02 | b | 22:52 | 18.63 [18.51–19.17] | 0.990 | 20.85 | 62.6 (67) | 2723 | 14523 | 250 | 13943 / 9062 | 5.0 | 4400 | 7.1 / 120 | 0.0 (0.0) | 0x400 |
| b:r03 | b | 22:58 | 18.57 [18.48–19.16] | 0.993 | 20.87 | 62.8 (67) | 2707 | 14519 | 247 | 13956 / 9068 | 4.9 | 4400 | 7.7 / 119 | 0.0 (0.0) | 0x400 |
| b:r04 | b | 23:03 | 18.60 [18.47–19.17] | 0.983 | 20.80 | 63.3 (67) | 2785 | 14753 | 255 | 13958 / 9072 | 5.0 | 4400 | 6.9 / 119 | 0.0 (0.0) | 0x400 |
| b:r05 | b | 23:09 | 18.57 [18.48–19.16] | 0.990 | 20.97 | 63.0 (68) | 2729 | 14569 | 252 | 13955 / 9076 | 5.0 | 4400 | 7.0 / 119 | 0.0 (0.0) | 0x400 |
| b:r06 | b | 23:15 | 18.56 [18.48–19.16] | 0.990 | 20.87 | 63.2 (67) | 2739 | 14612 | 249 | 13944 / 9083 | 4.9 | 4400 | 6.7 / 119 | 0.0 (0.0) | 0x400 |
| b:r07 | b | 23:21 | 18.34 [18.06–18.46] | 0.946 | 21.09 | 63.4 (68) | 2757 | 14619 | 253 | 13936 / 9090 | 5.0 | 4400 | 8.3 / 120 | 0.7 (1.8) | 0x400 |
| b:r08 | b | 23:26 | 18.42 [18.30–18.47] | 0.963 | 23.14 | 63.3 (67) | 2734 | 14529 | 250 | 13931 / 9094 | 4.9 | 4400 | 7.5 / 116 | 1.1 (1.9) | 0x400 |
| b:r09 | b | 23:32 | 18.61 [18.50–19.16] | 0.990 | 22.21 | 63.4 (67) | 2773 | 14753 | 256 | 13924 / 9098 | 5.0 | 4400 | 7.7 / 120 | 0.1 (0.9) | 0x400 |
| b:r10 | b | 23:38 | 18.63 [18.51–19.17] | 0.990 | 20.82 | 63.0 (68) | 2703 | 14490 | 249 | 13917 / 9102 | 4.9 | 4400 | 7.2 / 118 | 0.0 (0.0) | 0x400 |
| a05 | a | 23:51 | 18.66 [18.53–19.18] | 0.990 | 20.98 | 62.2 (68) | 2729 | 14521 | 252 | 14989 / 8126 | 4.9 | 4400 | 6.6 / 118 | 0.0 (0.0) | 0x400 |
| a06 | a | 00:15 | 18.55 [18.47–19.16] | 0.990 | 21.08 | 61.9 (67) | 2770 | 14664 | 254 | 14439 / 8641 | 5.0 | 4400 | 6.6 / 117 | 0.0 (0.0) | 0x400 |
| a07 | a | 00:23 | 18.54 [18.47–19.16] | 0.990 | 20.98 | 61.9 (67) | 2683 | 14343 | 248 | 14347 / 8730 | 4.9 | 4400 | 6.8 / 118 | 0.0 (0.0) | 0x400 |
| a08 | a | 00:31 | 18.52 [18.46–19.14] | 0.990 | 21.12 | 62.2 (68) | 2727 | 14397 | 251 | 14328 / 8735 | 4.9 | 4400 | 8.4 / 120 | 0.0 (0.0) | 0x400 |

Goodput over 18 rounds: min 18.34, max 18.77, spread (max-min)/max 2.3 %, sd 0.098.
- regime (a): n 8, mean 18.60, min 18.52, max 18.68, spread 0.9 %
- regime (b): n 10, mean 18.57, min 18.34, max 18.77, spread 2.3 %

## Rank correlation with goodput and with low-rate TPOT p50 (Spearman ρ, p; all rounds)

| variable | ρ vs goodput (p) | ρ vs TPOT p50 (p) | n |
|---|---|---|---|
| time | -0.49 (0.042) | 0.78 (0.0) | 18 |
| round index in regime (b) | -0.26 (0.464) | 0.33 (0.34) | 10 |
| GPU temp | -0.39 (0.119) | 0.54 (0.025) | 18 |
| SM clock | -0.16 (0.537) | 0.09 (0.716) | 18 |
| mem clock | -0.05 (0.828) | -0.04 (0.867) | 18 |
| power | -0.06 (0.806) | 0.3 (0.233) | 18 |
| WSL MemFree | 0.05 (0.844) | -0.14 (0.57) | 18 |
| WSL page cache | -0.08 (0.742) | 0.15 (0.547) | 18 |
| WSL MemAvailable | -0.49 (0.045) | 0.61 (0.008) | 18 |
| CPU busy | 0.04 (0.869) | 0.02 (0.932) | 18 |
| CPU steal | — (—) | — (—) | 18 |
| PSI cpu | -0.09 (0.724) | -0.0 (0.989) | 18 |
| Windows CPU % | -0.18 (0.473) | 0.1 (0.689) | 18 |
| Windows CPU perf % | 0.13 (0.604) | -0.41 (0.093) | 18 |
| Windows avail MB | 0.65 (0.004) | -0.82 (0.0) | 18 |
| foreign GPU % | -0.42 (0.089) | 0.62 (0.004) | 18 |

Foreign GPU processes seen during rounds (Windows GPU-engine counters, max % per process):

- b:r07: dwm 1.8
- b:r08: dwm 1.9
- b:r09: dwm 0.9, claude 0.8

## NVML energy, open-loop probes (all rounds, by offered rate)

Window = the probe's run_plan call (dispatch of all requests incl. the 15 s warm-up, plus drain). Counter = nvmlDeviceGetTotalEnergyConsumption read twice per window; power = 50 ms nvmlDeviceGetPowerUsage integral.

| rate req/s | n probes | window s | counter J | power-integral J | counter ÷ power | mean power W | J / output token (counter) | J / token (power) | net J / token (power − idle) | J / request (counter) | idle W |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 17.01 | 18 | 62.3 | 14843 | 15639 | 0.949 | 238.2 | 0.116 | 0.122 | 0.103 | 14.9 | 38.9 |
| 17.69 | 18 | 62.5 | 15141 | 15955 | 0.949 | 242.4 | 0.114 | 0.120 | 0.107 | 14.6 | 27.3 |
| 18.40 | 18 | 62.5 | 15259 | 16076 | 0.949 | 244.2 | 0.110 | 0.116 | 0.103 | 14.1 | 28.7 |
| 19.14 | 18 | 63.5 | 15612 | 16437 | 0.950 | 246.0 | 0.107 | 0.113 | 0.101 | 13.7 | 28.0 |
| 19.90 | 18 | 64.9 | 15950 | 16807 | 0.949 | 245.7 | 0.106 | 0.111 | 0.100 | 13.5 | 26.1 |

## NVML energy, closed-loop concurrency sweep (regime-(b) server, after its rounds)

| concurrency | window s | req/s | output tok/s | counter J | power-integral J | mean power W (counter) | J / output token (counter) | J / token (power) | net J / token | J / request (counter) | idle W |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 60.4 | 3.92 | 502 | 11535 | 12160 | 190.8 | 0.375 | 0.396 | 0.353 | 48.1 | 21.6 |
| 16 | 61.7 | 10.50 | 1344 | 13629 | 14387 | 220.9 | 0.163 | 0.172 | 0.120 | 20.9 | 70.6 |
| 64 | 63.9 | 18.64 | 2386 | 15619 | 16475 | 244.5 | 0.101 | 0.106 | 0.077 | 12.9 | 70.5 |

Closed-loop J figures cover the whole window including the 10 s warm-up; req/s and tok/s are the post-warm-up window (bench/loadgen/closed.py).

Counter check `nvml_counter_check_idle_1745.json` (17:30 PST): polled every 2 ms it updates every 104 ms (min increment 4156 mJ); poll none s → counter 17.73 W vs power.draw 18.02 W; poll 1.0 s → counter 18.02 W vs power.draw 17.95 W; poll 0.25 s → counter 20.15 W vs power.draw 17.89 W; poll 0.05 s → counter 32.1 W vs power.draw 18.01 W; poll 0.01 s → counter 65.15 W vs power.draw 18.26 W; poll 0.002 s → counter 76.75 W vs power.draw 18.7 W; poll none s → counter 17.42 W vs power.draw 18.11 W

Counter check `nvml_counter_check_idle_core.json` (22:09 PST): polled every 2 ms it updates every 105 ms (min increment 5351 mJ); poll none s → counter 16.74 W vs power.draw 17.34 W; poll 1.0 s → counter 18.05 W vs power.draw 17.42 W; poll 0.25 s → counter 23.01 W vs power.draw 17.3 W; poll 0.05 s → counter 44.83 W vs power.draw 17.41 W; poll 0.01 s → counter 70.25 W vs power.draw 17.67 W; poll 0.002 s → counter 75.39 W vs power.draw 18.35 W; poll none s → counter 16.47 W vs power.draw 17.45 W
