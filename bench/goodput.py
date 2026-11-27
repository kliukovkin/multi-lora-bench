"""Goodput search (docs/DESIGN.md, "Goodput"): the highest rate at which >= target of
scheduled requests meet the SLO. Bracket by doubling, then bisect geometrically until
hi/lo - 1 <= rel_precision. Invalid probes are never counted as pass or fail: an invalid
probe is retried once, and a second invalid result ends the search as undetermined."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

from .results import write_json


def search(probe: Callable[[float, Path], dict], run_dir: Path, lo: float, hi: float, target: float = 0.95,
           rel_precision: float = 0.10, max_probes: int = 10, mkdir: bool = True, min_rate: float | None = None) -> dict:
    """mkdir=False: the probe callable creates its own directories (bench/matrix.py) and gets d=None.
    A valid probe that is not stationary (bench/loadgen/runner.py:stationarity) counts as a fail:
    the offered rate is above what the engine sustains (DECISIONS.md C17)."""
    probes_dir = run_dir / "probes"
    if mkdir:
        probes_dir.mkdir(exist_ok=False)
    history: list[dict] = []

    def run(rate: float) -> bool | None:
        for attempt in (0, 1):
            if len(history) >= max_probes:
                raise _Budget()
            d = probes_dir / f"{len(history):02d}_rate{rate:.3f}" if mkdir else None
            s = probe(rate, d)
            h = {"rate": rate, "dir": d.name if d is not None else s.get("reused_from"), "valid": s["valid"], "invalid_reasons": s["invalid_reasons"],
                 "attainment": s["slo_attainment"],
                 "ttft_p99": (s["ttft_s"] or {}).get("p99"), "tpot_p99": (s["tpot_s"] or {}).get("p99"),
                 "send_lag_p99": (s["send_lag_s"] or {}).get("p99"), "attempt": attempt}
            history.append(h)
            print(f"  probe rate={rate:.3f} valid={h['valid']} attainment={h['attainment']}", flush=True)
            h["stationary"] = s.get("stationary")
            if s["valid"]:
                h["pass"] = s["slo_attainment"] >= target and s.get("stationary") is not False
                return h["pass"]
            # C44: invalid only because of late sends, and below target even if every late-sent request had
            # passed: a fail that the lag cannot have caused (overloaded rates; the client lags under overload)
            ub = s.get("attainment_ub_if_late_passed")
            if s.get("invalid_only_send_lag") and ub is not None and ub < target:
                h["pass"] = False
                h["counted_as_fail"] = f"send-lag only; attainment <= {ub:.3f} even if late sends passed (C44)"
                return False
        return None

    status, best, upper = "ok", None, None
    try:
        r = run(lo)
        if r is None:
            status = "undetermined: invalid probe at lower bound"
        elif not r:
            # lower bound fails: halve downwards (Task 5: baselines differ by orders of magnitude)
            upper, cur = lo, lo
            while True:
                cur /= 2
                floor = min_rate if min_rate is not None else lo / 64
                if cur < floor * (1 - 1e-9):
                    status = f"below the floor rate {floor:g}"
                    break
                r = run(cur)
                if r is None:
                    status = f"undetermined: invalid probe at {cur:.4f}"
                    break
                if r:
                    best = cur
                    break
                upper = cur
        else:
            best = lo
            while True:
                r = run(hi)
                if r is None:
                    status = f"undetermined: invalid probe at {hi}"
                    break
                if not r:
                    upper = hi
                    break
                best, hi = hi, hi * 2
        while status == "ok" and best is not None and upper is not None and upper / best - 1 > rel_precision:
            mid = math.sqrt(best * upper)
            r = run(mid)
            if r is None:
                status = f"undetermined: invalid probe at {mid:.3f}"
            elif r:
                best = mid
            else:
                upper = mid
    except _Budget:
        status = f"probe budget ({max_probes}) exhausted"
    except Exception as e:
        if type(e).__name__ != "GuardTripped":
            raise
        res = {"goodput_rps": None, "upper_bound_rps": upper, "status": f"aborted: foreign-load guard tripped ({e})",
               "best_valid_rps_before_abort": best, "target_attainment": target, "rel_precision": rel_precision,
               "probes": history}
        write_json(run_dir / "goodput.json", res)
        raise
    res = {"goodput_rps": best, "upper_bound_rps": upper, "status": status, "target_attainment": target,
           "rel_precision": rel_precision, "probes": history}
    write_json(run_dir / "goodput.json", res)
    return res


class _Budget(Exception):
    pass


def dense(ctx, base: dict, cfg: dict, run_dir: Path) -> dict:
    """Dense goodput design (Task 3, item 6): coarse bracket, then `grid_points` rates spaced by `step`
    (relative) around the bracket's geometric centre, `repeats` repeats each in randomized order,
    `duration` s probes scoring only requests scheduled after `exclude_first` s. Isotonic fit of
    attainment vs rate, goodput = the `target` crossing, block-bootstrap 95 % interval, plus the full
    per-probe attainment curve and repeat-to-repeat spread."""
    import json as _json
    import random as _random

    import numpy as np

    from .loadgen.runner import LoadSpec
    from .stats import block_bootstrap_crossing, crossing, isotonic_decreasing
    target = cfg.get("target", 0.95)
    co = cfg.get("coarse", {})
    # min_requests: a probe at a low rate runs long enough to hold that many requests (Task 5: model swap
    # sustains < 1 req/s); min_rate: the downward search stops there ("goodput below min_rate").
    mreq = cfg.get("min_requests", 0)
    if cfg.get("grid_centre"):
        # C41: a known knee (e.g. from an earlier night) -> skip the coarse search and centre the grid there
        coarse = {"status": f"skipped: grid_centre {cfg['grid_centre']} given", "goodput_rps": None,
                  "upper_bound_rps": None, "probes": []}
        centre = float(cfg["grid_centre"])
    else:
        coarse = None
    if coarse is None:
        coarse = search(lambda rate, d: ctx.probe(f"coarse:{rate:.4f}", LoadSpec(
                        rate=rate, duration_s=max(co.get("duration", 90), mreq / rate), **base)),
                    run_dir, lo=co.get("lo", 2), hi=co.get("hi", 4), target=target,
                    rel_precision=co.get("rel_precision", 0.10), max_probes=co.get("max_probes", 10), mkdir=False,
                    min_rate=co.get("min_rate"))
        if coarse["goodput_rps"] is None or coarse["upper_bound_rps"] is None:
            res = {"status": f"coarse search did not bracket: {coarse['status']}", "coarse": coarse}
            write_json(run_dir / "dense.json", res)
            return res
        centre = float(np.sqrt(coarse["goodput_rps"] * coarse["upper_bound_rps"]))
    k = cfg.get("grid_points", 5)
    step = cfg.get("step", 0.03)
    rates = [round(centre * (1 + step) ** (i - (k - 1) / 2), 4) for i in range(k)]
    order = [(r, rep) for rep in range(cfg.get("repeats", 3)) for r in rates]
    _random.Random(cfg.get("order_seed", 0)).shuffle(order)
    dur, excl = cfg.get("duration", 300), cfg.get("exclude_first", 60)
    probes, boot_in = [], []
    for rate, rep in order:
        s = ctx.probe(f"dense:{rate:.4f}:r{rep}", LoadSpec(rate=rate, duration_s=max(dur, excl + mreq / rate),
                                                           exclude_first_s=excl,
                                                           **{**base, "seed": base.get("seed", 0) + 1000 * (rep + 1)}))
        d = s.get("reused_from") or None
        probes.append({"rate": rate, "repeat": rep, "valid": s["valid"], "stationary": s["stationary"],
                       "attainment": s["slo_attainment"], "n": s["n_scored"], "fails": s["slo_fail_terms"],
                       "kv_usage_max": ((s.get("engine_metrics") or {}).get("kv_usage") or {}).get("max"),
                       "ttft_p99": (s["ttft_s"] or {}).get("p99"), "tpot_p99": (s["tpot_s"] or {}).get("p99")})
        if s["valid"]:
            src = ctx.run_dir if d is None else None
            recs_path = None
            for cand in sorted((ctx.run_dir / "probes").glob(f"*_dense_{rate:.4f}_r{rep}")):
                recs_path = cand / "requests.jsonl"
            if d is not None:
                from .repo_env import REPO
                recs_path = REPO / d / "requests.jsonl"
            if recs_path and recs_path.exists():
                rr = [_json.loads(x) for x in recs_path.read_text().splitlines()]
                rr = [x for x in rr if x["scheduled_s"] >= excl]
                boot_in.append({"rate": rate, "t": [x["scheduled_s"] for x in rr], "ok": [x["slo_fail"] is None for x in rr]})
            _ = src
    valid = [p for p in probes if p["valid"]]
    res = {"target": target, "coarse": coarse, "grid": rates, "order": order, "duration_s": dur, "exclude_first_s": excl,
           "probes": probes}
    if len({p["rate"] for p in valid}) >= 2:
        xs, fit = isotonic_decreasing(np.array([p["rate"] for p in valid]), np.array([p["attainment"] for p in valid]),
                                      np.array([p["n"] for p in valid]))
        x, st = crossing(xs, fit, target)
        res.update({"fit": {"rates": xs.tolist(), "attainment": fit.tolist()}, "goodput_rps": x, "crossing_status": st,
                    "bootstrap": block_bootstrap_crossing(boot_in, target, n_boot=cfg.get("n_boot", 1000))})
        spread = {}
        for r in rates:
            v = [p["attainment"] for p in valid if p["rate"] == r]
            if v:
                spread[str(r)] = {"n": len(v), "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None,
                                  "min": min(v), "max": max(v)}
        res["repeat_spread"] = spread
    write_json(run_dir / "dense.json", res)
    return res
