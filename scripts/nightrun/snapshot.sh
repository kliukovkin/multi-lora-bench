#!/usr/bin/env bash
# Night run 2026-11-27: boundary snapshot (called by bench.matrix `snapshot_cmd` before each cell / round, never
# inside a probe). Appends one JSON line: label, time, top Linux processes by CPU, WSL2 memory, Windows GPU process
# list (nvidia-smi.exe; WDDM shows names, not per-process utilization; that is in wincounters.jsonl).
out=results/nightrun-2026-11-27/snapshots.jsonl
label=${1:-?}
ps_top=$(ps -eo pcpu,rss,comm --sort=-pcpu --no-headers | head -8 | awk '{printf "%s%s:%s:%s", (NR>1?";":""), $3, $1, int($2/1024)}')
mem=$(awk '/^(MemFree|MemAvailable|Cached|Dirty|SwapFree):/{printf "%s\"%s\":%d", (n++?",":""), substr($1,1,length($1)-1), $2/1024}' /proc/meminfo)
win=$(timeout 20 /mnt/c/Windows/System32/nvidia-smi.exe --query-compute-apps=pid,name --format=csv,noheader 2>/dev/null \
      | sed 's/.*\\//' | tr -d '\r' | sort | uniq -c | awk '{printf "%s%s", (NR>1?";":""), $2}')
printf '{"t": %s, "label": "%s", "ps_top": "%s", "mem_mib": {%s}, "win_gpu_procs": "%s"}\n' \
  "$(date +%s.%N | cut -c1-14)" "$label" "$ps_top" "$mem" "$win" >> "$out"
