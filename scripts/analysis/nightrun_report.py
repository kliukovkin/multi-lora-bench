"""Night run 2026-11-27 report: per-round goodput with CI for the drift reference cell, joined to host / GPU /
Windows telemetry by time; rank correlations; NVML energy tables. Markdown on stdout.

    .venv-bench/bin/python scripts/analysis/nightrun_report.py > results/nightrun-2026-11-27/report.md
"""
from __future__ import annotations

import datetime as dt
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results/nightrun-2026-11-27"
MATRICES = [("nightrun-drift", "core"), ("nightrun-ext", "ext")]


def jl(p: Path):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def pst(t: float) -> str:
    return dt.datetime.fromtimestamp(t, dt.timezone(dt.timedelta(hours=-8))).strftime("%H:%M")


def probe_dirs(d: Path):
    for p in sorted((d / "probes").glob("*")):
        if (p / "summary.json").exists():
            yield p, json.loads((p / "summary.json").read_text())


def load_round(label, regime, block, d: Path, dense: dict):
    probes = []
    for p, s in probe_dirs(d):
        if "_dense_" not in p.name:
            continue
        m = s["meta"]
        probes.append({"rate": s["offered_rate"], "t0": m["t_start_wall"], "t1": m["t_start_wall"] + m["run_end_s"],
                       "att": s["slo_attainment"], "valid": s["valid"], "tpot_p50": (s["tpot_s"] or {}).get("p50"),
                       "ttft_p50": (s["ttft_s"] or {}).get("p50"), "energy": s.get("energy"),
                       "out_tok_s": s.get("output_tok_per_s")})
    if not probes:
        return None
    b = dense.get("bootstrap") or {}
    lo = min(probes, key=lambda x: x["rate"])
    mid = sorted(probes, key=lambda x: x["rate"])[len(probes) // 2]
    return {"label": label, "regime": regime, "block": block, "t0": min(p["t0"] for p in probes),
            "t1": max(p["t1"] for p in probes), "goodput": dense.get("goodput_rps"), "ci": b.get("ci95"),
            "boot_status": b.get("statuses"), "crossing_status": dense.get("crossing_status"), "probes": probes,
            "att_mid": mid["att"], "rate_mid": mid["rate"], "tpot_p50_lo": lo["tpot_p50"], "ttft_p50_lo": lo["ttft_p50"],
            "n_valid": sum(p["valid"] for p in probes)}


def collect():
    rounds, closed = [], []
    for name, block in MATRICES:
        ev = jl(REPO / "matrices" / f"{name}.events.jsonl")
        done = {e["cell"]: e for e in ev if e["event"] == "cell_done"}
        for e in ev:
            if e["event"] == "round_done":
                d = REPO / e["dir"]
                r = load_round(f"{e['cell']}:r{e['round']:02d}", "b", block, d, json.loads((d / "dense.json").read_text()))
                if r:
                    rounds.append(r)
        starts = {}
        for e in ev:
            if e["event"] == "cell_start":
                starts.setdefault(e["cell"], []).append(e["dir"])
        for cell, dirs in starts.items():
            if cell == "b":
                d = REPO / dirs[-1]
                for p, s in probe_dirs(d):
                    if "_closed_" in p.name:
                        closed.append({"conc": s["spec"]["concurrency"], "s": s})
                continue
            d = REPO / (done[cell]["dir"] if cell in done else dirs[-1])
            if (d / "dense.json").exists():
                r = load_round(cell, "a", block, d, json.loads((d / "dense.json").read_text()))
                if r:
                    r["launch_dir"] = str(d.relative_to(REPO))
                    rounds.append(r)
    rounds.sort(key=lambda r: r["t0"])
    return rounds, closed


def in_probes(t, r):
    return any(p["t0"] <= t <= p["t1"] for p in r["probes"])


def join_telemetry(rounds):
    tel = jl(OUT / "telemetry.jsonl")
    win = jl(OUT / "wincounters.jsonl")
    for r in rounds:
        xs = [x for x in tel if in_probes(x["t"], r)]
        ws = [x for x in win if r["t0"] <= x["t"] <= r["t1"]]
        g = lambda k: [x["gpu"][k] for x in xs if isinstance(x["gpu"].get(k), (int, float))]  # noqa: E731
        h = lambda k: [x["host"]["mem"][k] for x in xs if k in x["host"]["mem"]]  # noqa: E731
        mean = lambda v: round(st.mean(v), 2) if v else None  # noqa: E731
        r["tel"] = {"n": len(xs), "temp_c": mean(g("temp_c")), "temp_max_c": max(g("temp_c"), default=None),
                    "sm_mhz": mean(g("sm_mhz")), "mem_mhz": mean(g("mem_mhz")), "power_w": mean(g("power_w")),
                    "util": mean(g("util")), "mem_used_mib": mean(g("mem_used_mib")),
                    "throttle": sorted({x["gpu"]["throttle"] for x in xs if isinstance(x["gpu"].get("throttle"), int)}),
                    "memfree_mib": mean(h("MemFree")), "memavail_mib": mean(h("MemAvailable")),
                    "cached_mib": mean(h("Cached")), "swapfree_mib": mean(h("SwapFree")),
                    "cpu_busy": mean([x["host"]["cpu_busy_pct"] for x in xs]),
                    "cpu_steal": mean([x["host"]["cpu_steal_pct"] for x in xs if x["host"]["cpu_steal_pct"] is not None]),
                    "cpu_mhz": mean([x["host"]["cpu_mhz"]["mean"] for x in xs if x["host"].get("cpu_mhz")]),
                    "psi_cpu": mean([x["host"]["psi_cpu"] for x in xs if x["host"]["psi_cpu"] is not None]),
                    "psi_mem": mean([x["host"]["psi_mem"] for x in xs if x["host"]["psi_mem"] is not None])}
        fg, fg_names = [], {}
        for w in ws:
            tot = 0.0
            for pid, eng in (w.get("gpu") or {}).items():
                name = pid.split(":", 1)[1] if ":" in pid else ""
                if name.lower().startswith(("vmmem", "vmwp")):   # our engine: the WSL VM worker
                    continue
                u = sum(eng.values())
                tot += u
                fg_names[name or pid] = max(fg_names.get(name or pid, 0), u)
            fg.append(tot)
        r["win"] = {"n": len(ws), "cpu_pct": mean([w["cpu_pct"] for w in ws if w.get("cpu_pct") is not None]),
                    "cpu_perf_pct": mean([w["cpu_perf_pct"] for w in ws if w.get("cpu_perf_pct") is not None]),
                    "avail_mb": mean([w["avail_mb"] for w in ws if w.get("avail_mb") is not None]),
                    "foreign_gpu_pct": mean(fg), "foreign_gpu_max_pct": max(fg, default=None),
                    "foreign_top": sorted(fg_names.items(), key=lambda kv: -kv[1])[:3]}


def spearman(x, y):
    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    if len(pairs) < 5 or len({a for a, _ in pairs}) < 2:
        return None, len(pairs)
    def rank(v):
        v = np.asarray(v, float)
        o = np.argsort(v, kind="mergesort")
        r = np.empty(len(v))
        r[o] = np.arange(len(v))
        for u in np.unique(v):            # average ranks for ties
            r[v == u] = r[v == u].mean()
        return r
    x, y = rank([a for a, _ in pairs]), rank([b for _, b in pairs])
    if x.std() == 0 or y.std() == 0:
        return None, len(pairs)
    rho = float(np.corrcoef(x, y)[0, 1])
    rng = np.random.default_rng(0)           # two-sided permutation p-value, 10 000 shuffles
    perm = np.array([np.corrcoef(x, rng.permutation(y))[0, 1] for _ in range(10000)])
    return (round(rho, 2), round(float((np.abs(perm) >= abs(rho) - 1e-12).mean()), 3)), len(pairs)


def f(v, n=2):
    return "—" if v is None else (f"{v:.{n}f}" if isinstance(v, float) else str(v))


def main():
    rounds, closed = collect()
    join_telemetry(rounds)
    w = sys.stdout.write
    w("## Per-round results (reference cell: native, 20 adapters, Zipf 1.2, 16 slots)\n\n")
    w("Telemetry columns are means over the round's probe windows (load only).\n\n")
    w("| round | regime | start PST | goodput req/s [95 % CI] | att @ mid rate | TPOT p50 @ low rate ms | GPU °C (max) | SM MHz | "
      "mem MHz | power W | WSL MemFree / cache MiB | CPU busy % | CPU MHz | Win CPU % / perf % | foreign GPU % (max) | throttle |\n")
    w("|" + "---|" * 16 + "\n")
    for r in rounds:
        t, wn = r["tel"], r["win"]
        ci = f"[{r['ci'][0]:.2f}–{r['ci'][1]:.2f}]" if r["ci"] else "[—]"
        gp = f(r["goodput"]) if r["crossing_status"] in (None, "ok") else f"{r['crossing_status']} {f(r['goodput'])}"
        w(f"| {r['label']} | {r['regime']} | {pst(r['t0'])} | {gp} {ci} | {f(r['att_mid'], 3)} | "
          f"{f(r['tpot_p50_lo'] * 1000 if r['tpot_p50_lo'] else None, 2)} | {f(t['temp_c'], 1)} ({f(t['temp_max_c'])}) | "
          f"{f(t['sm_mhz'], 0)} | {f(t['mem_mhz'], 0)} | {f(t['power_w'], 0)} | {f(t['memfree_mib'], 0)} / {f(t['cached_mib'], 0)} | "
          f"{f(t['cpu_busy'], 1)} | {f(t['cpu_mhz'], 0)} | {f(wn['cpu_pct'], 1)} / {f(wn['cpu_perf_pct'], 0)} | "
          f"{f(wn['foreign_gpu_pct'], 1)} ({f(wn['foreign_gpu_max_pct'], 1)}) | {','.join(hex(x) for x in t['throttle'])} |\n")
    gs = [r["goodput"] for r in rounds if r["goodput"] is not None]
    if gs:
        w(f"\nGoodput over {len(gs)} rounds: min {min(gs):.2f}, max {max(gs):.2f}, spread (max-min)/max "
          f"{(max(gs) - min(gs)) / max(gs) * 100:.1f} %, sd {np.std(gs, ddof=1) if len(gs) > 1 else 0:.3f}.\n")
        for reg in ("a", "b"):
            v = [r["goodput"] for r in rounds if r["regime"] == reg and r["goodput"] is not None]
            if v:
                w(f"- regime ({reg}): n {len(v)}, mean {st.mean(v):.2f}, min {min(v):.2f}, max {max(v):.2f}, "
                  f"spread {(max(v) - min(v)) / max(v) * 100:.1f} %\n")
    w("\n## Rank correlation with goodput and with low-rate TPOT p50 (Spearman ρ, p; all rounds)\n\n")
    w("| variable | ρ vs goodput (p) | ρ vs TPOT p50 (p) | n |\n|---|---|---|---|\n")
    vars_ = [("time", lambda r: r["t0"]), ("round index in regime (b)", lambda r: int(r["label"].split(":r")[1]) if r["regime"] == "b" else None),
             ("GPU temp", lambda r: r["tel"]["temp_c"]), ("SM clock", lambda r: r["tel"]["sm_mhz"]),
             ("mem clock", lambda r: r["tel"]["mem_mhz"]), ("power", lambda r: r["tel"]["power_w"]),
             ("WSL MemFree", lambda r: r["tel"]["memfree_mib"]), ("WSL page cache", lambda r: r["tel"]["cached_mib"]),
             ("WSL MemAvailable", lambda r: r["tel"]["memavail_mib"]), ("CPU busy", lambda r: r["tel"]["cpu_busy"]),
             ("CPU steal", lambda r: r["tel"]["cpu_steal"]), ("PSI cpu", lambda r: r["tel"]["psi_cpu"]),
             ("Windows CPU %", lambda r: r["win"]["cpu_pct"]), ("Windows CPU perf %", lambda r: r["win"]["cpu_perf_pct"]),
             ("Windows avail MB", lambda r: r["win"]["avail_mb"]), ("foreign GPU %", lambda r: r["win"]["foreign_gpu_pct"])]
    for name, fn in vars_:
        x = [fn(r) for r in rounds]
        a, n = spearman(x, [r["goodput"] for r in rounds])
        b, _ = spearman(x, [r["tpot_p50_lo"] for r in rounds])
        w(f"| {name} | {a[0] if a else '—'} ({a[1] if a else '—'}) | {b[0] if b else '—'} ({b[1] if b else '—'}) | {n} |\n")
    w("\nForeign GPU processes seen during rounds (Windows GPU-engine counters, max % per process):\n\n")
    for r in rounds:
        if r["win"]["foreign_top"]:
            w(f"- {r['label']}: " + ", ".join(f"{n} {u:.1f}" for n, u in r["win"]["foreign_top"]) + "\n")
    # energy: open-loop probes of all rounds, by rate
    w("\n## NVML energy, open-loop probes (all rounds, by offered rate)\n\n")
    w("Window = the probe's run_plan call (dispatch of all requests incl. the 15 s warm-up, plus drain). Counter = "
      "nvmlDeviceGetTotalEnergyConsumption read twice per window; power = 50 ms nvmlDeviceGetPowerUsage integral.\n\n")
    w("| rate req/s | n probes | window s | counter J | power-integral J | counter ÷ power | mean power W | J / output token (counter) | "
      "J / token (power) | net J / token (power − idle) | J / request (counter) | idle W |\n|" + "---|" * 12 + "\n")
    by = {}
    for r in rounds:
        for p in r["probes"]:
            if p["energy"] and p["valid"]:
                by.setdefault(round(p["rate"], 2), []).append(p["energy"])
    for rate in sorted(by):
        es = by[rate]
        m = lambda k: st.mean([e[k] for e in es if e.get(k) is not None]) if any(e.get(k) is not None for e in es) else None  # noqa: E731
        w(f"| {rate:.2f} | {len(es)} | {f(m('window_s'), 1)} | {f(m('counter_j'), 0)} | {f(m('power_integral_j'), 0)} | "
          f"{f(m('counter_j') / m('power_integral_j'), 3)} | {f(m('counter_mean_w'), 1)} | {f(m('counter_j_per_token'), 3)} | "
          f"{f(m('power_integral_j_per_token'), 3)} | {f(m('power_net_j_per_token'), 3)} | {f(m('counter_j_per_request'), 1)} | "
          f"{f(m('idle_power_w'), 1)} |\n")
    w("\n## NVML energy, closed-loop concurrency sweep (regime-(b) server, after its rounds)\n\n")
    w("| concurrency | window s | req/s | output tok/s | counter J | power-integral J | mean power W (counter) | J / output token (counter) | "
      "J / token (power) | net J / token | J / request (counter) | idle W |\n|" + "---|" * 12 + "\n")
    for c in sorted(closed, key=lambda c: c["conc"]):
        s, e = c["s"], c["s"].get("energy") or {}
        w(f"| {c['conc']} | {f(e.get('window_s'), 1)} | {f(s['throughput_rps'])} | {f(s['output_tok_s'], 0)} | "
          f"{f(e.get('counter_j'), 0)} | {f(e.get('power_integral_j'), 0)} | {f(e.get('counter_mean_w'), 1)} | "
          f"{f(e.get('counter_j_per_token'), 3)} | {f(e.get('power_integral_j_per_token'), 3)} | "
          f"{f(e.get('power_net_j_per_token'), 3)} | {f(e.get('counter_j_per_request'), 1)} | {f(e.get('idle_power_w'), 1)} |\n")
    w("\nClosed-loop J figures cover the whole window including the 10 s warm-up; req/s and tok/s are the "
      "post-warm-up window (bench/loadgen/closed.py).\n")
    for p in sorted(OUT.glob("nvml_counter_check_*.json")):
        c = json.loads(p.read_text())
        w(f"\nCounter check `{p.name}` ({pst(c['t'])} PST): polled every 2 ms it updates every "
          f"{c['polled_2ms']['period_median_s'] * 1000:.0f} ms (min increment {c['polled_2ms']['increment_min_mj']} mJ); "
          + "; ".join(f"poll {x['poll_s'] or 'none'} s → counter {x['counter_mean_w']} W vs power.draw {x['power_draw_mean_w']} W"
                      for x in c["polling"]) + "\n")
    json.dump([{k: v for k, v in r.items() if k != "probes"} for r in rounds], open(OUT / "rounds.json", "w"), indent=1)


if __name__ == "__main__":
    main()
