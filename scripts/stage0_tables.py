#!/usr/bin/env python3
"""Print the STAGE0.md tables from results/ (read-only). Usage: .venv-bench/bin/python scripts/stage0_tables.py"""

import glob
import json
import os
import statistics

R = os.path.join(os.path.dirname(__file__), "..", "results")


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def cells(prefix):
    out = {}
    for d in sorted(glob.glob(f"{R}/*_{prefix}-q17b-128xr16all-zipf*-i512-o128")):
        name = os.path.basename(d)
        eng = name.split("_")[1]
        alpha = name.split("zipf")[1].split("-")[0]
        out[(eng, alpha)] = d
    return out


def summary(d):
    g = load(f"{d}/goodput.json") or {}
    e = load(f"{d}/engine.json") or {}
    r = load(f"{d}/result.json") or {}
    cal = (e.get("calibration") or [{}])[-1]
    lags = [p["send_lag_p99"] for p in g.get("probes", []) if p.get("send_lag_p99") is not None]
    return {"dir": os.path.basename(d), "goodput": g.get("goodput_rps"), "upper": g.get("upper_bound_rps"),
            "status": g.get("status"), "n_probes": len(g.get("probes", [])),
            "n_invalid": sum(1 for p in g.get("probes", []) if not p["valid"]),
            "max_lag_p99_ms": max(lags) * 1000 if lags else None,
            "kv_tokens": (e.get("kv_after_register") or {}).get("kv_tokens"),
            "kv_gib": (e.get("kv_after_register") or {}).get("kv_gib"),
            "ready_fp": cal.get("ready_footprint_gib", cal.get("footprint_gib")),
            "loaded_fp": cal.get("loaded_peak_footprint_gib"), "postrun": (r.get("postrun_guard") or {}).get("tripped"),
            "probes": g.get("probes", [])}


def fmt(x, f="{:.2f}"):
    return "—" if x is None else f.format(x)


old, new = cells("cell"), cells("cell2")
print("| engine | Zipf α | old goodput (req/s) | new goodput (req/s) | Δ new vs old | new bracket | new KV tokens | new loaded peak GiB |")
print("|---|---|---|---|---|---|---|---|")
for key in sorted(set(old) | set(new)):
    o = summary(old[key]) if key in old else {}
    n = summary(new[key]) if key in new else {}
    d = (n["goodput"] / o["goodput"] - 1) * 100 if o.get("goodput") and n.get("goodput") else None
    print(f"| {key[0]} | {key[1]} | {fmt(o.get('goodput'))} | {fmt(n.get('goodput'))} | {fmt(d, '{:+.1f} %')} | "
          f"{fmt(n.get('goodput'))}–{fmt(n.get('upper'))} | {n.get('kv_tokens', '—')} | {fmt(n.get('loaded_fp'))} |")
print()
print("Per-probe attainment at matching rates (old -> new):")
for key in sorted(set(old) & set(new)):
    o, n = summary(old[key]), summary(new[key])
    om = {round(p["rate"], 3): p for p in o["probes"] if p["valid"]}
    nm = {round(p["rate"], 3): p for p in n["probes"] if p["valid"]}
    common = sorted(set(om) & set(nm))
    rows = [f"{r:g}: {om[r]['attainment']:.3f}->{nm[r]['attainment']:.3f}" for r in common]
    print(f"  {key}: " + ", ".join(rows))
    print(f"      new: status={n['status']}, probes={n['n_probes']} (invalid {n['n_invalid']}), "
          f"max p99 send lag {fmt(n['max_lag_p99_ms'])} ms, post-run guard tripped={n['postrun']}")
