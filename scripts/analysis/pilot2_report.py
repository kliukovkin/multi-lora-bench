"""Tables for PILOT2.md (Task 6). Prints markdown; changes nothing.

    .venv-bench/bin/python scripts/analysis/pilot2_report.py

Sources: matrices/pilot.events.jsonl (the 2026-11-26 pilot: native-default = max_loras 16, base, merged-n1),
matrices/pilot2.events.jsonl (groups A-D), matrices/pilot2-v029.events.jsonl (group E),
matrices/stage0b-dense.events.jsonl (group F).

Goodput of a configuration = the 95 %-attainment crossing of an isotonic (decreasing) fit over all of its valid
dense probes, pooled across the cells listed for it (e.g. the 6 interleaved rounds of group B). CI = block
bootstrap (10 s blocks within each probe, 1000 replicates). Ratio CI = percentile interval of the ratio of
independent bootstrap replicates of numerator and denominator. A crossing above the highest grid rate is a
lower bound (">="); below the lowest, an upper bound ("<").
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from bench.stats import block_bootstrap_crossing, crossing, isotonic_decreasing  # noqa: E402

TARGET = 0.95
ROUNDS = (1, 2, 3, 4, 5, 6)   # group B rounds; 4-6 are the C46 extension
N_BOOT = 1000


def events(name):
    p = REPO / "matrices" / f"{name}.events.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


EV = {m: events(m) for m in ("pilot", "pilot2", "pilot2-v029", "stage0b-dense", "versions-smoke")}


def done_dir(m, cell):
    d = None
    for e in EV[m]:
        if e["event"] == "cell_done" and e["cell"] == cell:
            d = REPO / e["dir"]
    return d


def status(m, cell):
    st = None
    for e in EV[m]:
        if e["cell"] == cell and e["event"] in ("cell_done", "cell_failed"):
            st = "done" + (" (truncated)" if e.get("truncated") else "") if e["event"] == "cell_done" else f"failed: {e.get('reason', '')[:80]}"
    return st


# C45: extension cells pooled with their parent cell
EXTRA = {("pilot2", "native-n128-z0.8-ml32"): [("pilot2", "native-n128-z0.8-ml32-low")]}


def dense_inputs(m, cell, dir_prefix=None):
    """Valid dense probes of a cell (latest per key): fit points and bootstrap inputs. dir_prefix keeps only
    probes from run directories starting with it (one launch of a resumed cell)."""
    d = done_dir(m, cell)
    if d is None:
        return [], []
    excl = 15.0
    dj = d / "dense.json"
    if dj.exists():
        excl = json.loads(dj.read_text()).get("exclude_first_s", excl)
    latest = {}
    for e in EV[m]:
        if e["event"] == "probe_done" and e["cell"] == cell and e["key"].startswith("dense:"):
            latest[e["key"]] = e
    pts, boot = [], []
    for k, e in latest.items():
        if not e.get("valid") or (dir_prefix and not e["dir"].startswith(dir_prefix)):
            continue
        rate = float(k.split(":")[1])
        rq = REPO / e["dir"] / "requests.jsonl"
        if not rq.exists():
            continue
        rr = [json.loads(x) for x in rq.read_text().splitlines()]
        rr = [x for x in rr if x["scheduled_s"] >= excl]
        if not rr:
            continue
        ok = [x["slo_fail"] is None for x in rr]
        pts.append((rate, float(np.mean(ok)), len(rr)))
        boot.append({"rate": rate, "t": [x["scheduled_s"] for x in rr], "ok": ok})
    return pts, boot


def goodput(sources, dir_prefix=None):
    """sources: [(matrix, cell)]. Pooled point estimate, status, CI and bootstrap samples."""
    pts, boot = [], []
    for m, c in [x for src in sources for x in [src] + EXTRA.get(src, [])]:
        p, b = dense_inputs(m, c, dir_prefix)
        pts += p
        boot += b
    if len({p[0] for p in pts}) < 2:
        return None
    xs, fit = isotonic_decreasing(np.array([p[0] for p in pts]), np.array([p[1] for p in pts]),
                                  np.array([p[2] for p in pts]))
    x, st = crossing(xs, fit, TARGET)
    if x is None:   # below/above the grid: report the grid edge as a bound
        x = float(min(xs)) if st == "below_grid" else float(max(xs))
    bs = block_bootstrap_crossing(boot, TARGET, n_boot=N_BOOT, return_samples=True)
    return {"g": x, "status": st, "ci": bs["ci95"], "samples": np.array(bs["samples"]), "n_probes": len(pts),
            "rates": sorted({p[0] for p in pts})}


def ratio_ci(a, b, seed=0):
    if not a or not b or len(a["samples"]) == 0 or len(b["samples"]) == 0:
        return None
    rng = np.random.default_rng(seed)
    n = min(len(a["samples"]), len(b["samples"]))
    r = rng.permutation(a["samples"])[:n] / rng.permutation(b["samples"])[:n]
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def gstr(v):
    if v is None:
        return "—"
    pre = "≥ " if v["status"] == "above_grid" else ("< " if v["status"] == "below_grid" else "")
    ci = f" [{v['ci'][0]:.2f}–{v['ci'][1]:.2f}]" if v["ci"] else ""
    return f"{pre}{v['g']:.2f}{ci}"


def rstr(a, b):
    if a is None or b is None:
        return "—"
    r = a["g"] / b["g"]
    bound = a["status"] != "ok" or b["status"] != "ok"
    ci = ratio_ci(a, b)
    return f"{r:.2f}×" + (f" [{ci[0]:.2f}–{ci[1]:.2f}]" if ci else "") + (" (bound involved)" if bound else "")


def kv(m, cell):
    """KV tokens of every launch whose probes are pooled for this cell (resumed cells / extensions: several)."""
    vals = []
    for mm, c in [(m, cell)] + EXTRA.get((m, cell), []):
        dirs = []
        for e in EV[mm]:
            if e["event"] == "cell_start" and e["cell"] == c and e["dir"] not in dirs:
                dirs.append(e["dir"])
        for dd in dirs:
            f = REPO / dd / "result.json"
            if f.exists():
                k = (json.loads(f.read_text()).get("kv") or {}).get("kv_tokens")
                if k and k not in vals:
                    vals.append(k)
    return " / ".join(str(v) for v in vals) if vals else None


def tp(m, cell, conc):
    d = done_dir(m, cell)
    if d is None or not (d / "result.json").exists():
        return None
    t = (json.loads((d / "result.json").read_text()).get("throughput") or {}).get(str(conc)) or {}
    return t.get("throughput_rps")


def main():
    out = []
    P = print
    # ---------------------------------------------------------------- per workload, native sweep
    P("## Native-default vs native-best vs merged vs base, per adapter count\n")
    P("Goodput, req/s at 95 % attainment, [95 % CI]. native-default = max_loras 16 (pilot, 2026-11-26 night 1).\n")
    base = goodput([("pilot", "base")])
    base2 = goodput([("pilot2", f"base-r{i}") for i in ROUNDS])
    P("| n | Zipf | max_loras | native goodput | KV tokens | c8 req/s | c32 req/s | source |")
    P("|---|---|---|---|---|---|---|---|")
    best = {}
    for n, z in [(20, "1.2"), (20, "0.8"), (128, "1.2"), (128, "0.8")]:
        rows = [(16, "pilot", f"native-n{n}-z{z}")]
        if n == 20 and z == "1.2":
            rows.append((16, "pilot2", "native-n20-z1.2-recentred"))
        for ml in ((32,) if n == 20 else (32, 64, 128)):
            rows.append((ml, "pilot2", f"native-n{n}-z{z}-ml{ml}"))
        cand = []
        for ml, m, c in rows:
            g = goodput([(m, c)])
            st = status(m, c)
            P(f"| {n} | {z} | {ml} | {gstr(g)} | {kv(m, c) or '—'} | {tp(m, c, 8) or '—'} | {tp(m, c, 32) or '—'} | "
              f"`{c}` ({m}{'' if st == 'done' else ', ' + str(st)}) |")
            # n20-z1.2: the pilot's ml16 cell is an above-grid bound, superseded by the re-centred re-measurement
            if g and not (n == 20 and z == "1.2" and m == "pilot"):
                cand.append((g["g"] if g["status"] != "below_grid" else 0, ml, m, c, g))
        dflt = goodput([("pilot", f"native-n{n}-z{z}")])
        if n == 20 and z == "1.2":   # the re-centred grid replaces the pilot's above-grid lower bound
            dflt = goodput([("pilot2", "native-n20-z1.2-recentred")]) or dflt
        b = max(cand, key=lambda x: x[0]) if cand else None
        best[(n, z)] = {"default": dflt, "best": b[4] if b else None, "best_ml": b[1] if b else None,
                        "best_cell": (b[2], b[3]) if b else None}
    P("")
    # C43/C44 note: ml128-z1.2 was resumed after the 15:31 trip on a launch with more KV (22528 vs 20480)
    first = "results/20261126T230905Z"
    g1 = goodput([("pilot2", "native-n128-z1.2-ml128")], dir_prefix=first)
    P(f"native-n128-z1.2-ml128 from its first launch only (20480 KV tokens, probes before the 15:31 trip): {gstr(g1)}.\n")
    # ---------------------------------------------------------------- headline table
    P("### Summary per adapter count\n")
    n1 = {"native": goodput([("pilot2", f"native-n1-r{i}") for i in ROUNDS]),
          "merged": goodput([("pilot2", f"merged-n1-r{i}") for i in ROUNDS]), "base": base2}
    n1_p = {"native": goodput([("pilot", "native-n1")]), "merged": goodput([("pilot", "merged-n1")]), "base": base}
    n2 = {"native": goodput([("pilot2", "native-n2")]), "merged": goodput([("pilot2", "merged-n2-k2")])}
    n1_night = "night 2" if n1["native"] else "night 1 (group B not run)"
    n1 = {k: n1[k] or n1_p[k] for k in n1}
    P("| n | Zipf | native-default | native-best (max_loras) | merged (no reloads) | base | base ÷ native-default | base ÷ native-best | merged ÷ native-best |")
    P("|---|---|---|---|---|---|---|---|---|")
    P(f"| 1 | — | {gstr(n1['native'])} | = default (1 adapter) | {gstr(n1['merged'])} (1 copy) | {gstr(n1['base'])} | "
      f"{rstr(n1['base'], n1['native'])} | {rstr(n1['base'], n1['native'])} | {rstr(n1['merged'], n1['native'])} |")
    P(f"| 2 | — | {gstr(n2['native'])} | = default (2 adapters) | {gstr(n2['merged'])} (2 copies) | {gstr(base2 or base)} | "
      f"{rstr(base2 or base, n2['native'])} | {rstr(base2 or base, n2['native'])} | {rstr(n2['merged'], n2['native'])} |")
    for (n, z), v in best.items():
        P(f"| {n} | {z} | {gstr(v['default'])} | {gstr(v['best'])} ({v['best_ml']}) | reloads: bound only (PILOT.md) | "
          f"{gstr(base2 or base)} | {rstr(base2 or base, v['default'])} | {rstr(base2 or base, v['best'])} | — |")
    P(f"\nbase = group B pooled (rounds 1-6) where available, else the pilot's base cell; the n = 1 row is {n1_night}. "
      "Bare base serves no adapter.\n")
    P("### n = 1, pilot (night 1) vs group B (interleaved rounds, night 2)\n")
    P("| configuration | night 1 (pilot, 4 rates × 3) | night 2 (pooled rounds) | rates night 2 |")
    P("|---|---|---|---|")
    for k in ("native", "merged", "base"):
        P(f"| {k} | {gstr(n1_p[k])} | {gstr(n1[k])} | {', '.join(f'{r:g}' for r in (n1[k] or {}).get('rates', []))} |")
    P(f"\nmerged ÷ native at n = 1: night 1 {rstr(n1_p['merged'], n1_p['native'])}; night 2 {rstr(n1['merged'], n1['native'])}.")
    P(f"base ÷ merged at n = 1 (night 2): {rstr(n1['base'], n1['merged'])}.\n")
    # per-round values (drift check)
    P("Per round (night 2): " + "; ".join(
        f"{k} r{i}: {gstr(goodput([('pilot2', f'{k}-n1-r{i}' if k != 'base' else f'base-r{i}')]))}"
        for i in ROUNDS for k in ("native", "merged", "base")) + "\n")
    # C46: within-round ratios (each round's 3 cells ran back to back, so slow drift cancels)
    P("Within-round ratios (night 2; each round's three cells ran back to back):\n")
    P("| round | native | merged | base | merged ÷ native | base ÷ native |")
    P("|---|---|---|---|---|---|")
    for i in ROUNDS:
        g = {k: goodput([("pilot2", f"{k}-n1-r{i}" if k != "base" else f"base-r{i}")]) for k in ("native", "merged", "base")}
        if all(v is None for v in g.values()):
            continue
        P(f"| r{i} | {gstr(g['native'])} | {gstr(g['merged'])} | {gstr(g['base'])} | {rstr(g['merged'], g['native'])} | "
          f"{rstr(g['base'], g['native'])} |")
    P("")
    # ---------------------------------------------------------------- spreads surviving native-best
    P("### Spreads after native-best\n")
    P("| comparison | n | Zipf | with native-default | with native-best | ≥ 1.3× with native-best? |")
    P("|---|---|---|---|---|---|")
    rows = [("merged ÷ native (adapter-serving, no reloads)", 1, "—", n1["merged"], n1["native"], n1["native"]),
            ("merged ÷ native (adapter-serving, no reloads, 2 copies)", 2, "—", n2["merged"], n2["native"], n2["native"]),
            ("base ÷ native (base serves no adapter)", 1, "—", n1["base"], n1["native"], n1["native"])]
    for (n, z), v in best.items():
        rows.append(("base ÷ native (base serves no adapter)", n, z, base2 or base, v["default"], v["best"]))
    for (n, z), v in best.items():   # same engine, only the GPU adapter-slot setting differs
        rows.append(("native-best ÷ native-default (max_loras only)", n, z, v["best"], v["default"], v["default"]))
    for name, n, z, a, d, bst in rows:
        r_b = (a["g"] / bst["g"]) if a and bst else None
        lo = ratio_ci(a, bst)
        verdict = "—" if r_b is None else ("yes" if (lo and lo[0] >= 1.3) else ("point ≥ 1.3, CI reaches below" if r_b >= 1.3 else "no"))
        P(f"| {name} | {n} | {z} | {rstr(a, d)} | {rstr(a, bst)} | {verdict} |")
    P("\nIn the native-best ÷ native-default rows, both columns show the same ratio (best over default).\n")
    # drift bracket: base measured on night 1 (pilot) vs night 2 (group B pooled)
    P("Drift bracket for base ÷ native-best (base reference from night 1 vs night 2):\n")
    P("| n | Zipf | native-best | base night 1 ÷ native-best | base night 2 ÷ native-best |")
    P("|---|---|---|---|---|")
    for (n, z), v in best.items():
        P(f"| {n} | {z} | {gstr(v['best'])} | {rstr(base, v['best'])} | {rstr(base2 or base, v['best'])} |")
    P("")
    # ---------------------------------------------------------------- version point
    P("### Version sensitivity (group E: vLLM 0.29.0 vs 0.34.0, native, max_loras 16)\n")
    vs = status("versions-smoke", "v0.29.0-pin-cudahome")
    P(f"0.29.0 smoke cell: {vs or 'not run'}.\n")
    if EV["pilot2-v029"]:
        P("| cell | 0.29.0 goodput | 0.34.0 goodput (pilot) | 0.29 ÷ 0.34 | 0.29 c32 req/s | 0.34 c32 req/s |")
        P("|---|---|---|---|---|---|")
        for c, c34 in (("v029-native-n1", "native-n1"), ("v029-native-n20-z1.2", "native-n20-z1.2")):
            a, b = goodput([("pilot2-v029", c)]), goodput([("pilot", c34)])
            P(f"| {c} ({status('pilot2-v029', c) or 'not run'}) | {gstr(a)} | {gstr(b)} | {rstr(a, b)} | "
              f"{tp('pilot2-v029', c, 32) or '—'} | {tp('pilot', c34, 32) or '—'} |")
        P("")
    # ---------------------------------------------------------------- SGLang
    sg = status("stage0b-dense", "sglang-dense-z1.2")
    P(f"### Group F: SGLang dense cell (stage0b-dense, equal_kv arm): {sg or 'not run'}\n")
    if sg and sg.startswith("done"):
        d = done_dir("stage0b-dense", "sglang-dense-z1.2")
        dn = json.loads((d / "result.json").read_text()).get("dense") or {}
        P(f"goodput {dn.get('goodput_rps')} req/s, CI {(dn.get('bootstrap') or {}).get('ci95')}, status {dn.get('crossing_status')}\n")
    # ---------------------------------------------------------------- foreign memory flags (C43)
    P("### Valid probes with desktop memory growth above the old 256 MiB margin (C43)\n")
    flagged = []
    for e in EV["pilot2"]:
        if e["event"] != "probe_done" or not e.get("valid"):
            continue
        f = REPO / e["dir"] / "summary.json"
        if not f.exists():
            continue
        g = json.loads(f.read_text()).get("guard") or {}
        if (g.get("mem_growth_over_ref_mib") or 0) > 256:
            flagged.append((e["cell"], e["key"], g["mem_growth_over_ref_mib"], g.get("foreign_mem_est_max_mib")))
    if flagged:
        P("| cell | probe | growth over reference, MiB | est. foreign memory, MiB |")
        P("|---|---|---|---|")
        for row in flagged:
            P("| " + " | ".join(str(x) for x in row) + " |")
    else:
        P("None.")
    P(f"\n{len(flagged)} flagged valid probes in total.\n")
    # ---------------------------------------------------------------- cell status
    P("### Cell status (night 2)\n")
    import yaml
    for m in ("pilot2", "pilot2-v029"):
        f = REPO / "matrices" / f"{m}.yaml"
        for c in yaml.safe_load(f.read_text())["cells"]:
            P(f"- {m} / {c['id']}: {status(m, c['id']) or 'not run'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
