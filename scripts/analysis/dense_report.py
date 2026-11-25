#!/usr/bin/env python3
"""Item 6: recompute the dense goodput analysis from whatever probes of a dense cell finished
(works for cells stopped by the deadline). Read-only. Usage: dense_report.py <cell run dir>..."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench.stats import block_bootstrap_crossing, crossing, isotonic_decreasing  # noqa: E402

for d in map(Path, sys.argv[1:]):
    cell = json.load(open(d / "cell.json"))["cell"]["dense"]
    excl, target = cell.get("exclude_first", 60), cell.get("target", 0.95)
    rows, boot = [], []
    for p in sorted((d / "probes").glob("*")):
        s = json.load(open(p / "summary.json"))
        kind = "dense" if "_dense_" in p.name else "coarse"
        rep = p.name.rsplit("_r", 1)[1] if kind == "dense" else "-"
        rows.append((kind, s["offered_rate"], rep, s["valid"], s["stationary"], s["slo_attainment"], s["n_scored"],
                     (s["ttft_s"] or {}).get("p99"), (s["tpot_s"] or {}).get("p99"), s["slo_fail_terms"]))
        if kind == "dense" and s["valid"]:
            rr = [json.loads(x) for x in open(p / "requests.jsonl")]
            rr = [x for x in rr if x["scheduled_s"] >= excl]
            boot.append({"rate": s["offered_rate"], "t": [x["scheduled_s"] for x in rr], "ok": [x["slo_fail"] is None for x in rr]})
    print(f"## {d.name}")
    print("| phase | rate | repeat | valid | stationary | attainment | n | TTFT p99 | TPOT p99 | fails ttft/tpot |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for k, r, rep, v, st, a, n, t, tp, f in rows:
        print(f"| {k} | {r:.3f} | {rep} | {v} | {st} | {a:.4f} | {n} | {t:.2f} s | {tp*1000:.1f} ms | {f['ttft']}/{f['tpot']} |")
    dense = [r for r in rows if r[0] == "dense" and r[3]]
    if len({r[1] for r in dense}) >= 2:
        xs, fit = isotonic_decreasing(np.array([r[1] for r in dense]), np.array([r[5] for r in dense]), np.array([r[6] for r in dense]))
        x, st = crossing(xs, fit, target)
        b = block_bootstrap_crossing(boot, target, n_boot=1000)
        print(f"\nisotonic fit: {dict(zip([round(v, 3) for v in xs], [round(v, 4) for v in fit]))}")
        print(f"goodput (95 % crossing): {x} ({st}); block-bootstrap 95 % CI {b['ci95']} (statuses {b['statuses']})")
        for r in sorted({r[1] for r in dense}):
            v = [q[5] for q in dense if q[1] == r]
            print(f"  rate {r:.3f}: n={len(v)} attainment mean {np.mean(v):.4f} sd {np.std(v, ddof=1) if len(v) > 1 else float('nan'):.4f} range [{min(v):.4f}, {max(v):.4f}]")
    print()
