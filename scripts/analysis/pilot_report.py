"""Tables for PILOT.md from matrices/pilot.events.jsonl (Task 5). Prints markdown; changes nothing.

    .venv-bench/bin/python scripts/analysis/pilot_report.py [--matrix pilot]

Per configuration and (n adapters, Zipf): dense goodput (95 % SLO attainment crossing, bootstrap 95 % CI),
closed-loop throughput at fixed concurrency, TTFT/TPOT p50/p99 at that concurrency, swaps per second,
and every ratio to the native path. The GO criterion (Task 5): the spread between configurations
(max/min of a metric across configurations of the same workload) is >= 1.3x somewhere.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CONFIGS = ["native", "base", "merged", "swap"]


def latest_cells(name: str) -> dict[str, Path]:
    evs = [json.loads(x) for x in (REPO / "matrices" / f"{name}.events.jsonl").read_text().splitlines()]
    out = {}
    for e in evs:
        if e["event"] == "cell_done":
            out[e["cell"]] = REPO / e["dir"]
    return out


def parse_id(cid: str):
    if cid == "base":
        return "base", None, None
    parts = cid.split("-")
    cfg, n = parts[0], int(parts[1][1:])
    z = parts[2][1:] if len(parts) > 2 else None
    return cfg, n, z


def load(d: Path) -> dict:
    r = json.loads((d / "result.json").read_text())
    e = json.loads((d / "engine.json").read_text())
    dn = r.get("dense") or {}
    gp = dn.get("goodput_rps")
    status = dn.get("crossing_status") or dn.get("status")
    if gp is None and (dn.get("coarse") or {}).get("status", "").startswith("below the floor"):
        status = dn["coarse"]["status"]
    tp = r.get("throughput") or {}
    swaps = [p.get("swaps", {}).get("per_s") for p in (dn.get("probes") or []) if isinstance(p, dict)]
    return {"dir": d.relative_to(REPO), "goodput": gp, "ci": (dn.get("bootstrap") or {}).get("ci95"), "status": status,
            "coarse_bracket": [(dn.get("coarse") or {}).get("goodput_rps"), (dn.get("coarse") or {}).get("upper_bound_rps")],
            "tp": tp, "kv_tokens": (r.get("kv") or {}).get("kv_tokens"), "knobs": e.get("mapped_knobs"),
            "footprint_gib": e.get("footprint_gib"), "cold": r.get("cold_catalog", {}).get("slo_attainment"),
            "check": "skipped" if (r.get("adapter_check_start") or {}).get("skipped") else
                     (r.get("adapter_check_start") or {}).get("ok"),
            "dense_probes": dn.get("probes") or [], "_swaps": swaps}


def fmt(x, nd=2):
    return "—" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def ci_str(ci):
    return "—" if not ci else f"{ci[0]:.2f}–{ci[1]:.2f}"


def pct(tp, conc, key, q):
    s = tp.get(str(conc)) or {}
    v = (s.get(key) or {}).get(q)
    return None if v is None else v * 1000


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", default="pilot")
    a = ap.parse_args(argv)
    cells = latest_cells(a.matrix)
    data = {cid: load(d) for cid, d in cells.items()}
    base = data.get("base")
    workloads = sorted({(n, z) for cid in data for _, n, z in [parse_id(cid)] if n is not None},
                       key=lambda w: (w[0], w[1] or ""))
    print("## Goodput (req/s at 95 % SLO attainment; TTFT 1 s, TPOT 50 ms) and ratio native / configuration\n")
    print("| n | Zipf | configuration | goodput | 95 % CI | native ÷ config | KV tokens | status | cell |")
    print("|---|---|---|---|---|---|---|---|---|")
    spreads = []
    for n, z in workloads:
        row = {}
        for cfg in CONFIGS:
            if cfg == "base":
                v = base
            else:
                cid = f"{cfg}-n{n}" + (f"-z{z}" if z else "")
                v = data.get(cid)
                if v is None and cfg == "swap" and n == 1:
                    v = data.get("merged-n1")    # one merged model: merged == swap at n = 1
            if v is not None:
                row[cfg] = v
        nat = (row.get("native") or {}).get("goodput")
        for cfg, v in row.items():
            ratio = (nat / v["goodput"]) if nat and v["goodput"] else None
            print(f"| {n} | {z or '—'} | {cfg}{' (n-independent)' if cfg == 'base' else ''} | {fmt(v['goodput'])} | "
                  f"{ci_str(v['ci'])} | "
                  f"{fmt(ratio)} | {fmt(v['kv_tokens'])} | {v['status']} | `{v['dir'].name}` |")
        gps = {c: v["goodput"] for c, v in row.items() if v["goodput"]}
        floor = {c: v for c, v in row.items() if not v["goodput"]}
        if len(gps) >= 2:
            hi, lo = max(gps.values()), min(gps.values())
            spreads.append(("goodput", n, z, hi / lo, max(gps, key=gps.get), min(gps, key=gps.get), sorted(floor)))
        # throughput spread
        for conc in (8, 32):
            tps = {c: (v["tp"].get(str(conc)) or {}).get("throughput_rps") for c, v in row.items()}
            tps = {c: t for c, t in tps.items() if t}
            if len(tps) >= 2:
                spreads.append((f"throughput c{conc}", n, z, max(tps.values()) / min(tps.values()), max(tps, key=tps.get),
                                min(tps, key=tps.get), []))
    print("\n## Closed-loop throughput and latency at fixed concurrency (TTFT from send)\n")
    print("| n | Zipf | configuration | conc | req/s | native ÷ config | out tok/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | swaps |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for n, z in workloads:
        for conc in (8, 32):
            nat_cid = f"native-n{n}" + (f"-z{z}" if z else "")
            nat = ((data.get(nat_cid) or {}).get("tp", {}).get(str(conc)) or {}).get("throughput_rps")
            for cfg in CONFIGS:
                v = base if cfg == "base" else data.get(f"{cfg}-n{n}" + (f"-z{z}" if z else ""))
                if v is None:
                    continue
                s = v["tp"].get(str(conc)) or {}
                if not s:
                    continue
                t = s.get("throughput_rps")
                print(f"| {n} | {z or '—'} | {cfg} | {conc} | {fmt(t)} | {fmt(nat / t if nat and t else None)} | "
                      f"{fmt(s.get('output_tok_s'), 0)} | {fmt(pct(v['tp'], conc, 'ttft_s', 'p50'), 0)} / "
                      f"{fmt(pct(v['tp'], conc, 'ttft_s', 'p99'), 0)} | {fmt(pct(v['tp'], conc, 'tpot_s', 'p50'), 1)} / "
                      f"{fmt(pct(v['tp'], conc, 'tpot_s', 'p99'), 1)} | {fmt((s.get('swaps') or {}).get('n'))} |")
    print("\n## Spread between configurations (max / min on the same workload)\n")
    print("| metric | n | Zipf | spread | best | worst | configurations below the floor rate |")
    print("|---|---|---|---|---|---|---|")
    for m, n, z, sp, b, w, fl in sorted(spreads, key=lambda x: -x[3]):
        print(f"| {m} | {n} | {z or '—'} | {sp:.2f}x | {b} | {w} | {', '.join(fl) or '—'} |")
    ok = [s for s in spreads if s[3] >= 1.3]
    nonswap = [s for s in spreads if s[3] >= 1.3 and "swap" not in (s[4], s[5])]
    print(f"\nGO criterion (spread >= 1.3x somewhere): {'MET' if ok else 'NOT MET'} "
          f"({len(ok)} of {len(spreads)} comparisons; {len(nonswap)} without the swap configuration)")
    print("\n## Cells\n")
    print("| cell | knobs | footprint GiB | adapter check | cold-catalog attainment |")
    print("|---|---|---|---|---|")
    for cid, v in sorted(data.items()):
        print(f"| {cid} | {v['knobs']} | {fmt(v['footprint_gib'])} | {v['check']} | {fmt(v['cold'], 3)} |")
    missing = [c["id"] for c in __import__("yaml").safe_load((REPO / "matrices" / f"{a.matrix}.yaml").read_text())["cells"]
               if c["id"] not in data]
    if missing:
        print(f"\nNot completed: {', '.join(missing)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
