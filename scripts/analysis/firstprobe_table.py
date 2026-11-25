#!/usr/bin/env python3
"""Item 8 table: TTFT tail of the first vs second probe per first-probe cell (read-only)."""
import glob, json, os
for d in sorted(glob.glob(os.path.join(os.path.dirname(__file__), "../../results/*_stage0b-firstprobe-*"))):
    rows = []
    for p in sorted(glob.glob(d + "/probes/*")):
        s = json.load(open(p + "/summary.json"))
        recs = [json.loads(x) for x in open(p + "/requests.jsonl")]
        early = [r["ttft_s"] for r in recs if r["ttft_s"] is not None and r["scheduled_s"] < 10]
        rows.append(f"{os.path.basename(p).split('_')[-1]}: ttft p50 {s['ttft_s']['p50']:.3f} p99 {s['ttft_s']['p99']:.3f} "
                    f"max {s['ttft_s']['max']:.3f} first10s-max {max(early) if early else float('nan'):.3f}")
    print(os.path.basename(d).split("firstprobe-")[1], " | ".join(rows))
