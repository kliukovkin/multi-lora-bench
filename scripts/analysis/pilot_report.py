"""Tables for PILOT.md from matrices/pilot.events.jsonl (Task 5). Prints markdown; changes nothing.

    .venv-bench/bin/python scripts/analysis/pilot_report.py [--matrix pilot]

Per configuration and (n adapters, Zipf): dense goodput (95 % SLO attainment crossing, bootstrap 95 % CI),
closed-loop throughput at fixed concurrency, TTFT/TPOT p50/p99 at that concurrency, swaps, and every ratio to
the native path. GO criterion (Task 5): the spread between configurations (max/min of a metric across
configurations of the same workload) is >= 1.3x somewhere. Owner, 2026-11-26: report three spreads separately --
all configurations; without model swap; without any cell that reloads weights during the run (model swap, and
merged with more adapters than copies).

Goodput values carry a kind: "point" (dense crossing inside the grid), "lower" (crossing above the grid: the
true goodput is >= the value), "upper" (no tested rate passed: goodput < the value), or a bracket [lo, hi) from
the coarse search of a truncated cell. Ratios built from bounds are printed as ">= x".
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CONFIGS = ["native", "base", "merged", "swap"]
TARGET = 0.95


def events(name):
    return [json.loads(x) for x in (REPO / "matrices" / f"{name}.events.jsonl").read_text().splitlines() if x.strip()]


def parse_id(cid: str):
    if cid == "base":
        return "base", None, None
    parts = cid.split("-")
    return parts[0], int(parts[1][1:]), (parts[2][1:] if len(parts) > 2 else None)


def reloads(cid: str, copies) -> bool:
    cfg, n, _ = parse_id(cid)
    return cfg == "swap" or (cfg == "merged" and n is not None and copies is not None and n > copies)


def coarse_bracket(evs, cid):
    """From valid coarse/cold probes of a cell: highest passing rate, lowest failing rate (pass = attainment
    >= target and stationary)."""
    pts = {}
    for e in evs:
        if e["event"] == "probe_done" and e["cell"] == cid and e.get("valid") and e["key"].startswith("coarse:"):
            pts[float(e["key"].split(":")[1])] = (e["attainment"], e["stationary"])
    ok = [r for r, (a, st) in pts.items() if a >= TARGET and st]
    bad = [r for r, (a, st) in pts.items() if not (a >= TARGET and st)]
    lo = max(ok) if ok else None
    hi = min([r for r in bad if lo is None or r > lo], default=None)
    return lo, hi, sorted(pts.items())


def load(evs, cid, d: Path, trunc) -> dict:
    r = json.loads((d / "result.json").read_text()) if (d / "result.json").exists() else {}
    e = json.loads((d / "engine.json").read_text()) if (d / "engine.json").exists() else {}
    dn = r.get("dense") or {}
    copies = (e.get("mapped_knobs") or {}).get("copies")
    gp, kind, status = dn.get("goodput_rps"), None, dn.get("crossing_status") or dn.get("status")
    lo, hi, pts = coarse_bracket(evs, cid)
    if gp is not None:
        kind = "lower" if dn.get("crossing_status") == "above_grid" else ("upper" if dn.get("crossing_status") == "below_grid" else "point")
    elif lo is not None or hi is not None:
        gp, kind = (lo, "bracket") if lo is not None else (hi, "upper")
        status = (f"truncated ({trunc})" if trunc else status) or "coarse only"
    probes = [x for x in evs if x["event"] == "probe_done" and x["cell"] == cid]
    flagged = []
    for x in probes:
        sp = REPO / x["dir"] / "summary.json"
        if sp.exists():
            s = json.loads(sp.read_text())
            if s.get("send_lag_flag"):
                flagged.append(f"{x['key']}: {s['send_lag_flag']}")
    tr = e.get("swap_transient") or {}
    return {"dir": d, "goodput": gp, "kind": kind, "hi": hi if kind == "bracket" else None,
            "ci": (dn.get("bootstrap") or {}).get("ci95"), "status": status, "tp": r.get("throughput") or {},
            "kv_tokens": (r.get("kv") or {}).get("kv_tokens"), "knobs": e.get("mapped_knobs"), "copies": copies,
            "footprint_gib": e.get("footprint_gib"), "transient_mib": tr.get("transient_mib"),
            "cold": (r.get("cold_catalog") or {}).get("slo_attainment"),
            "check": "skipped" if (r.get("adapter_check_start") or {}).get("skipped") else (r.get("adapter_check_start") or {}).get("ok"),
            "truncated": trunc, "coarse_pts": pts, "flagged": flagged, "reloads": reloads(cid, copies)}


def fmt(x, nd=2):
    return "—" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def gp_str(v):
    if v["goodput"] is None:
        return "—"
    g = v["goodput"]
    return {"point": f"{g:.2f}", "lower": f"≥ {g:.2f}", "upper": f"< {g:.2f}",
            "bracket": f"{g:.2f}–{v['hi']:.2f}" if v["hi"] else f"≥ {g:.2f}"}[v["kind"]]


def ratio(num, den):
    """num/den as (value, is_lower_bound). Bounds: num lower -> ratio lower; den upper/bracket -> ratio lower
    (using den's upper end); num upper or den lower -> ratio is an upper bound (not used for GO)."""
    if not num or not den or num["goodput"] is None or den["goodput"] is None:
        return None, None
    if num is den:
        return 1.0, "point"
    n, d = num["goodput"], den["goodput"]
    if den["kind"] == "bracket":
        d = den["hi"] or d
        if den["hi"] is None:
            return None, None
    if num["kind"] == "upper" or den["kind"] == "lower":
        return n / d, "upper"
    lower = num["kind"] == "lower" or den["kind"] in ("upper", "bracket")
    return n / d, ("lower" if lower else "point")


def rstr(x, k):
    return "—" if x is None else (f"≥ {x:.2f}" if k == "lower" else (f"≤ {x:.2f}" if k == "upper" else f"{x:.2f}"))


def pct(tp, conc, key, q):
    v = ((tp.get(str(conc)) or {}).get(key) or {}).get(q)
    return None if v is None else v * 1000


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", default="pilot")
    a = ap.parse_args(argv)
    evs = events(a.matrix)
    cells, trunc = {}, {}
    for e in evs:
        if e["event"] == "cell_done":
            cells[e["cell"]] = REPO / e["dir"]
            trunc[e["cell"]] = e.get("truncated")
    data = {cid: load(evs, cid, d, trunc[cid]) for cid, d in cells.items()}
    base = data.get("base")
    wls = sorted({(n, z) for cid in data for _, n, z in [parse_id(cid)] if n is not None}, key=lambda w: (w[0], w[1] or ""))

    def row_of(n, z):
        row = {}
        for cfg in CONFIGS:
            v = base if cfg == "base" else data.get(f"{cfg}-n{n}" + (f"-z{z}" if z else ""))
            if v is None and cfg == "swap" and n == 1:
                v = data.get("merged-n1")   # one merged model: merged == swap at n = 1, no reloads
            if v is not None:
                row[cfg] = v
        return row

    print("## Goodput (req/s at 95 % SLO attainment; TTFT 1 s, TPOT 50 ms) and native ÷ configuration\n")
    print("| n | Zipf | configuration | reloads weights | goodput | 95 % CI | native ÷ config | KV tokens | status |")
    print("|---|---|---|---|---|---|---|---|---|")
    spreads = []
    for n, z in wls:
        row = row_of(n, z)
        nat = row.get("native")
        for cfg, v in row.items():
            r, k = ratio(nat, v)
            print(f"| {n} | {z or '—'} | {cfg}{' (n-independent)' if cfg == 'base' else ''} | {'yes' if v['reloads'] else 'no'} | "
                  f"{gp_str(v)} | {fmt(v['ci'][0]) + '–' + fmt(v['ci'][1]) if v['ci'] else '—'} | {rstr(r, k)} | "
                  f"{fmt(v['kv_tokens'])} | {v['status']} |")
        # spread = best / worst, as a lower bound where bounds are involved
        cand = {c: v for c, v in row.items() if v["goodput"] is not None}
        for c1, v1 in cand.items():
            for c2, v2 in cand.items():
                if c1 == c2:
                    continue
                r, k = ratio(v1, v2)
                if r is not None and k != "upper" and r >= 1:
                    spreads.append(("goodput", n, z, r, k, c1, c2, v1["reloads"] or v2["reloads"], "swap" in (c1, c2)))
        for conc in (8, 32):
            tps = {c: (v["tp"].get(str(conc)) or {}).get("throughput_rps") for c, v in row.items()}
            tps = {c: t for c, t in tps.items() if t}
            for c1 in tps:
                for c2 in tps:
                    if c1 != c2 and tps[c1] >= tps[c2]:
                        spreads.append((f"throughput c{conc}", n, z, tps[c1] / tps[c2], "point", c1, c2,
                                        row[c1]["reloads"] or row[c2]["reloads"], "swap" in (c1, c2)))

    print("\n## Closed-loop throughput and latency at fixed concurrency (TTFT from send)\n")
    print("| n | Zipf | configuration | conc | req/s | native ÷ config | out tok/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | swaps |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for n, z in wls:
        row = row_of(n, z)
        for conc in (8, 32):
            nat = ((row.get("native") or {}).get("tp", {}).get(str(conc)) or {}).get("throughput_rps")
            for cfg, v in row.items():
                s = v["tp"].get(str(conc)) or {}
                if not s:
                    continue
                t = s.get("throughput_rps")
                print(f"| {n} | {z or '—'} | {cfg} | {conc} | {fmt(t)} | {fmt(nat / t if nat and t else None)} | "
                      f"{fmt(s.get('output_tok_s'), 0)} | {fmt(pct(v['tp'], conc, 'ttft_s', 'p50'), 0)} / "
                      f"{fmt(pct(v['tp'], conc, 'ttft_s', 'p99'), 0)} | {fmt(pct(v['tp'], conc, 'tpot_s', 'p50'), 1)} / "
                      f"{fmt(pct(v['tp'], conc, 'tpot_s', 'p99'), 1)} | {fmt((s.get('swaps') or {}).get('n'))} |")

    def best_per(sel):
        out = {}
        for s in sel:
            key = (s[0], s[1], s[2])
            if key not in out or s[3] > out[key][3]:
                out[key] = s
        return sorted(out.values(), key=lambda x: -x[3])

    sets = [("all configurations", spreads),
            ("without model swap", [s for s in spreads if not s[8]]),
            ("without any cell that reloads weights during the run", [s for s in spreads if not s[7]])]
    for title, sel in sets:
        print(f"\n## Spread — {title} (max ÷ min on the same workload)\n")
        print("| metric | n | Zipf | spread | best | worst |")
        print("|---|---|---|---|---|---|")
        b = best_per(sel)
        for m, n, z, sp, k, hi, lo, *_ in b:
            print(f"| {m} | {n} | {z or '—'} | {rstr(sp, k)}x | {hi} | {lo} |")
        go = [s for s in b if s[3] >= 1.3]
        print(f"\n**GO criterion ({title}): {'MET' if go else 'NOT MET'}** — {len(go)} of {len(b)} workload/metric "
              f"comparisons with spread ≥ 1.3x" + (f"; largest {rstr(b[0][3], b[0][4])}x ({b[0][0]}, n={b[0][1]}, {b[0][5]} vs {b[0][6]})" if b else ""))

    print("\n## Cells\n")
    print("| cell | knobs | footprint GiB | swap transient MiB | adapter check | cold attainment | truncated | probes flagged for late sends |")
    print("|---|---|---|---|---|---|---|---|")
    for cid, v in sorted(data.items()):
        print(f"| {cid} | {v['knobs']} | {fmt(v['footprint_gib'])} | {fmt(v['transient_mib'])} | {v['check']} | "
              f"{fmt(v['cold'], 3)} | {v['truncated'] or '—'} | {'; '.join(v['flagged']) or '—'} |")
    print("\n### Coarse probes of truncated or bracket-only cells (rate: attainment, stationary)\n")
    for cid, v in sorted(data.items()):
        if v["kind"] in ("bracket", "upper") and v["coarse_pts"]:
            print(f"- {cid}: " + ", ".join(f"{r:g}: {a:.3f}{'' if st else ' (not stationary)'}" for r, (a, st) in v["coarse_pts"]))
    import yaml
    missing = [c["id"] for c in yaml.safe_load((REPO / "matrices" / f"{a.matrix}.yaml").read_text())["cells"] if c["id"] not in data]
    if missing:
        print(f"\nNot completed: {', '.join(missing)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
