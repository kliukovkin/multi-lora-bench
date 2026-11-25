#!/usr/bin/env python3
"""Read-only tables for STAGE0B.md from results/ (re-applies the current stationarity rule, C21)."""

import glob
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench.loadgen.runner import Record, stationarity  # noqa: E402

R = Path(__file__).resolve().parents[2] / "results"


def j(p):
    return json.load(open(p)) if os.path.exists(p) else None


def restat(probe_dir):
    recs = [Record(**{k: v for k, v in json.loads(x).items() if k in Record.__dataclass_fields__})
            for x in open(probe_dir / "requests.jsonl")]
    em = j(probe_dir / "engine_metrics.json") or {}
    s = j(probe_dir / "summary.json")
    return stationarity(recs, engine_waiting=[tuple(v) for v in (em.get("series") or {}).get("waiting", [])],
                        t_from=s.get("exclude_first_s", 0.0))


def probe_rows(matrix):
    for d in sorted(R.glob(f"*_{matrix}-*")):
        res = j(d / "result.json") or {}
        cal = res.get("calibration") or {}
        for p in sorted((d / "probes").glob("*")) if (d / "probes").exists() else []:
            s = j(p / "summary.json")
            if not s:
                continue
            st = restat(p)
            em = s.get("engine_metrics") or {}
            yield {"cell": d.name.split(f"{matrix}-", 1)[1], "probe": p.name.split("_", 2)[-1], "valid": s["valid"],
                   "stationary_old": s["stationary"], "stationary": st["stationary"], "att": s["slo_attainment"],
                   "fails": s["slo_fail_terms"], "ttft_p99": (s["ttft_s"] or {}).get("p99"),
                   "tpot_p99": (s["tpot_s"] or {}).get("p99"), "gap_max_p99": (s.get("gap_max_s") or {}).get("p99"),
                   "kv_max": (em.get("kv_usage") or {}).get("max"), "waiting_max": (em.get("waiting") or {}).get("max"),
                   "preempt": em.get("preemptions_during_probe"),
                   "miss_s": (s.get("adapter_slots") or {}).get("simulated_lru_misses_per_s"),
                   "slots": (s.get("adapter_slots") or {}).get("slots"),
                   "buckets": {k: v["attainment"] for k, v in (s.get("attainment_by_popularity") or {}).items()},
                   "kv_tokens": (res.get("kv") or {}).get("kv_tokens"), "loaded": cal.get("loaded_peak_footprint_gib"),
                   "ready": cal.get("ready_footprint_gib"), "dir": str(p.relative_to(R.parent))}


def f(x, fmt="{:.3f}"):
    return "—" if x is None else fmt.format(x)


if __name__ == "__main__":
    for m in sys.argv[1:] or ["stage0b-binding", "stage0b-firstprobe"]:
        print(f"## {m}")
        print("| cell | probe | att | fails ttft/tpot | stationary (C21) | TTFT p99 | TPOT p99 | KV max | waiting max | "
              "LRU misses/s | head/mid/tail | KV tok | loaded GiB |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in probe_rows(m):
            b = r["buckets"]
            print(f"| {r['cell']} | {r['probe']} | {f(r['att'])} | {r['fails']['ttft']}/{r['fails']['tpot']} | "
                  f"{r['stationary']} | {f(r['ttft_p99'], '{:.2f} s')} | {f(r['tpot_p99'] and r['tpot_p99'] * 1000, '{:.1f} ms')} | "
                  f"{f(r['kv_max'], '{:.2f}')} | {f(r['waiting_max'], '{:.0f}')} | {f(r['miss_s'], '{:.1f}')} | "
                  f"{f(b.get('head'), '{:.2f}')}/{f(b.get('middle'), '{:.2f}')}/{f(b.get('tail'), '{:.2f}')} | "
                  f"{r['kv_tokens']} | {f(r['loaded'], '{:.2f}')} |")
        print()
