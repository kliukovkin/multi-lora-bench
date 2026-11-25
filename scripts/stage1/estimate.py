#!/usr/bin/env python3
"""Time and cost estimate for a matrix before renting (Task 4, item 2). Read-only; no GPU.

    .venv-bench/bin/python scripts/stage1/estimate.py matrices/stage1-rehearsal.yaml --usd-per-hour 1.0

Per-cell model, with overheads from stage-0/0b logs (scaled where marked):
  guard calibration 60 s + startup S_engine (8B, warm caches; the first launch per engine adds JIT
  compile) x launches (1 with equal_kv or a calibration-cache hit, else E[launches]) + registration
  (n_adapters x size x s_per_MiB) + high water (~25 s burst + 12 s overload + drain) + warmup/checks
  (~40 s) + cold-catalog probe (90 s + overhead) + touch-all (n/50 s + drain) + probes
  (duration + per-probe overhead: 9 s idle windows + drain ~ one E2E) + shutdown/post-run (~40 s).
Coarse search: expected probes from stage 0b (7). Dense: 15 x 300 s.
"""
import argparse
import yaml

P = {"startup_s": {"vllm": 150, "sglang": 110}, "first_launch_extra_s": {"vllm": 300, "sglang": 240},
     "launches_equal_loaded": 2.5, "register_s_per_mib": {"vllm": 0.0015, "sglang": 0.0025},
     "adapter_mib": {8: 87, 16: 175, 32: 349, 64: 698, "census": 368}, "high_water_s": 90, "checks_s": 40,
     "probe_overhead_s": 15, "shutdown_s": 40, "coarse_expected_probes": 7, "guard_cal_s": 60}


def rank_of(adapters):
    for r in (8, 16, 32, 64):
        if f"-r{r}-" in adapters:
            return r
    return "census"


def cell_seconds(c, defaults, first_launch):
    d = {**defaults, **c}
    eng = d["engine"]
    ec = {**defaults.get("engine_config", {}), **c.get("engine_config", {})}
    n = d.get("n_adapters", 128)
    launches = 1 if ec.get("memory_arm", "equal_kv") != "equal_loaded" else P["launches_equal_loaded"]
    t = P["guard_cal_s"] + launches * P["startup_s"][eng] + (P["first_launch_extra_s"][eng] if first_launch else 0)
    t += launches * (n * P["adapter_mib"][rank_of(d["adapters"])] * P["register_s_per_mib"][eng] + P["high_water_s"])
    t += P["checks_s"] + P["shutdown_s"]
    if d.get("cold_probe", {}) is not False:
        t += 90 + P["probe_overhead_s"] + n / 50 + 10
    for p in d.get("probes", []):
        t += p.get("duration", 60) + P["probe_overhead_s"]
    if "goodput" in d:
        t += P["coarse_expected_probes"] * (d["goodput"].get("duration", 90) + P["probe_overhead_s"])
    if "dense" in d:
        g = d["dense"]
        t += P["coarse_expected_probes"] * (g["coarse"].get("duration", 90) + P["probe_overhead_s"])
        t += g.get("grid_points", 5) * g.get("repeats", 3) * (g.get("duration", 300) + P["probe_overhead_s"])
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("matrix")
    ap.add_argument("--usd-per-hour", type=float, default=None, help="GPU VM price; prints cost if given")
    a = ap.parse_args()
    m = yaml.safe_load(open(a.matrix))
    seen, rows = set(), []
    for c in m["cells"]:
        eng = c.get("engine")
        t = cell_seconds(c, m.get("defaults", {}), eng not in seen)
        seen.add(eng)
        rows.append((c["id"], t))
    tot = sum(t for _, t in rows)
    for cid, t in rows[:5]:
        print(f"  {cid:60s} {t / 60:6.1f} min")
    if len(rows) > 5:
        print(f"  ... {len(rows) - 5} more cells")
    print(f"{m['name']}: {len(rows)} cells, mean {tot / len(rows) / 60:.0f} min/cell, total {tot / 3600:.1f} h"
          + (f", ~${tot / 3600 * a.usd_per_hour:.0f} at ${a.usd_per_hour}/h (+ provisioning ~1 h)" if a.usd_per_hour else ""))
    if m.get("full_design_cells"):
        full = tot / len(rows) * m["full_design_cells"]
        print(f"full design: {m['full_design_cells']} cells ~ {full / 3600:.0f} h"
              + (f", ~${full / 3600 * a.usd_per_hour:.0f}" if a.usd_per_hour else "") + " (same per-cell mean)")


if __name__ == "__main__":
    main()
