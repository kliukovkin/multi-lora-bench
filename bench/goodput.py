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
           rel_precision: float = 0.10, max_probes: int = 10) -> dict:
    probes_dir = run_dir / "probes"
    probes_dir.mkdir(exist_ok=False)
    history: list[dict] = []

    def run(rate: float) -> bool | None:
        for attempt in (0, 1):
            if len(history) >= max_probes:
                raise _Budget()
            d = probes_dir / f"{len(history):02d}_rate{rate:.3f}"
            s = probe(rate, d)
            h = {"rate": rate, "dir": d.name, "valid": s["valid"], "invalid_reasons": s["invalid_reasons"],
                 "attainment": s["slo_attainment"],
                 "ttft_p99": (s["ttft_s"] or {}).get("p99"), "tpot_p99": (s["tpot_s"] or {}).get("p99"),
                 "send_lag_p99": (s["send_lag_s"] or {}).get("p99"), "attempt": attempt}
            history.append(h)
            print(f"  probe rate={rate:.3f} valid={h['valid']} attainment={h['attainment']}", flush=True)
            if s["valid"]:
                h["pass"] = s["slo_attainment"] >= target
                return h["pass"]
        return None

    status, best, upper = "ok", None, None
    try:
        r = run(lo)
        if r is None:
            status = "undetermined: invalid probe at lower bound"
        elif not r:
            status, upper = f"below lower bound {lo}", lo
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
            while status == "ok" and upper is not None and upper / best - 1 > rel_precision:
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
