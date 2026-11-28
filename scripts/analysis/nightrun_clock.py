"""Night run 2026-11-27 (C52): guest-clock error per round and clock-corrected goodput.

Two independent estimates of x = how fast the WSL2 guest clock ran against real time:
  * telemetry steps: telemetry.py targets a 2 s guest-wall period; backward wall-clock steps show up as short
    intervals. each loop iteration takes 2 s of guest monotonic time, and the wall clock (kept on real time by the steps)
    advances 2N + sum(steps), so x = -sum(steps) / (2N + sum(steps)) over the round's window.
  * NVML: counter J (integrated on the GPU) / power-integral J (NVML power x guest time.monotonic intervals)
    = real time / guest time, so x = 1/ratio - 1, averaged over the round's probes.
First-order correction: real rate = nominal rate x (1 + x) (the SLOs stay x % tighter in real time).

Usage: .venv-bench/bin/python scripts/analysis/nightrun_clock.py > results/nightrun-2026-11-27/clock.md
"""

from __future__ import annotations

import glob
import json
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results/nightrun-2026-11-27"
B = REPO / "results/20261128T064417Z_vllm_nightrun-drift-b"
DIP = {"b:r07", "b:r08", "b:r09"}   # desktop GPU use (dwm), excluded from the hourly table


def tel_times(name):
    t = []
    p = OUT / name
    if not p.exists():
        return np.array([])
    for line in open(p):
        try:
            t.append(json.loads(line)["t"])
        except (ValueError, KeyError):
            pass
    return np.array(t)


TEL = [tel_times(n) for n in ("telemetry.jsonl", "telemetry_sidecar_y02.jsonl", "telemetry_post.jsonl")]


def x_steps(t0, t1):
    for T in TEL:
        if len(T) < 2:
            continue
        dt = np.diff(T)
        m = (T[1:] >= t0) & (T[1:] <= t1) & (np.abs(dt) < 30)
        if m.sum() < 30:
            continue
        d = dt[m]
        step = np.where(np.abs(d - 2.0) > 0.2, d - 2.0, 0.0).sum()
        return -step / (len(d) * 2.0 + step)   # monotonic elapsed 2N; real = guest wall elapsed = 2N + step (step < 0)
    return None


def probes(base):
    out = {}
    for p in glob.glob(str(base) + "/probes/*_dense_*/summary.json"):
        out[float(p.split("_dense_")[1].split("_")[0])] = json.load(open(p))
    return out


def round_rows():
    rows = []
    for r in json.load(open(OUT / "rounds.json")):
        base = B / f"round{int(r['label'].split('r')[-1]):02d}" if r["regime"] == "b" else REPO / r["launch_dir"]
        rows.append((r["label"], r["t0"], r["t1"], r["goodput"], r.get("crossing_status"), probes(base)))
    for pat in ("sidecar-y0*", "post-z0*", "post2-w0*"):
        for d in sorted(glob.glob(str(REPO / f"results/20261128T*_vllm_nightrun-{pat}"))):
            dense = Path(d) / "dense.json"
            if not dense.exists():
                continue
            g = json.load(open(dense))
            ps = probes(d)
            ts = [s["meta"]["t_start_wall"] for s in ps.values()]
            label = d.rsplit("-", 1)[-1]
            rows.append((label, min(ts), max(ts) + 70, g.get("goodput_rps"), g.get("crossing_status"), ps))
    return rows


def main():
    rows = []
    for label, t0, t1, gp, cs, ps in round_rows():
        ratio = np.mean([s["energy"]["counter_j"] / s["energy"]["power_integral_j"] for s in ps.values()])
        xs, xe = x_steps(t0, t1), 1 / ratio - 1
        lo = ps[min(ps)]
        rows.append(dict(label=label, t0=t0, xs=xs, xe=xe, ratio=ratio, gp=gp, cs=cs,
                         tpot=lo["tpot_s"]["p50"] * 1e3, att=[ps[k]["slo_attainment"] for k in sorted(ps)],
                         rates=sorted(ps)))
    print("## Guest clock error per round (C52)\n")
    print("x = how fast the guest clock ran (telemetry steps; NVML = 1/(counter ÷ power integral) − 1). "
          "Corrected goodput = nominal × (1 + x_steps), first order.\n")
    print("| round | start PST | x steps | x NVML | counter ÷ power | goodput nominal (status) | × (1 + x) | "
          "TPOT p50 @ lowest rate ms | attainment by rate |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        xs = f"{100 * r['xs']:.2f} %" if r["xs"] is not None else "—"
        corr = f"{r['gp'] * (1 + r['xs']):.2f}" if r["xs"] is not None and r["gp"] else "—"
        att = " ".join(f"{a:.3f}" for a in r["att"])
        print(f"| {r['label']} | {time.strftime('%H:%M', time.localtime(r['t0']))} | {xs} | {100 * r['xe']:.2f} % | "
              f"{r['ratio']:.4f} | {r['gp']:.2f} ({r['cs']}) | {corr} | {r['tpot']:.2f} | {att} |")
    core = [r for r in rows if r["xs"] is not None and r["label"][0] in "abx" and r["label"] not in DIP]
    a = np.array([r["xs"] for r in core])
    b = np.array([r["xe"] for r in core])
    print(f"\nCore + extension rounds (n {len(core)}, dips excluded): corr(x steps, x NVML) {np.corrcoef(a, b)[0, 1]:.2f}, "
          f"mean x NVML − x steps {100 * np.mean(b - a):.2f} points.")
    g = np.array([r["gp"] * (1 + r["xs"]) for r in core])
    print(f"Corrected goodput {g.min():.2f}–{g.max():.2f} (sd {g.std():.3f}); nominal "
          f"{min(r['gp'] for r in core):.2f}–{max(r['gp'] for r in core):.2f}.\n")
    print("## By hour (core + extension, dips b:r07–r09 excluded)\n")
    print("| hour PST | rounds | x steps | x NVML | goodput nominal | × (1 + x) |")
    print("|---|---|---|---|---|---|")
    hours = {}
    for r in core:
        hours.setdefault(time.localtime(r["t0"]).tm_hour, []).append(r)
    for h in sorted(hours, key=lambda h: (h < 12, h)):
        v = hours[h]
        f = lambda k: np.mean([q[k] for q in v])
        print(f"| {h:02d}:00 | {len(v)} | {100 * f('xs'):.2f} % | {100 * f('xe'):.2f} % | {f('gp'):.2f} | "
              f"{np.mean([q['gp'] * (1 + q['xs']) for q in v]):.2f} |")


if __name__ == "__main__":
    main()
