"""Run the cells of matrices/p0.json (docs/P0.md).

The runner talks to an engine through a small `Driver`, so the same code path runs against vLLM or SGLang
on the GPU and against the toy engine in the tests (bench/loadgen/toyengine.py: ToyDriver).

One cell:
  cold   evict the adapter files from the page cache (method recorded), start a fresh engine with nothing
         loaded, run one seed at the matched rate for 600 s or until 20 % of the catalog is expected to be
         touched; the measured share touched must reach that too.
  warm   start, run 60 s windows of the target stream until the adapter hit rate is steady, search goodput
         (reference cells publish theirs), then one 600 s run per seed at the matched rate.
Every scored run carries canary probes (bench/canary.py) and splits latency by the adapter's residency at
arrival, taken from the engine's load events or reported as unknown.

A cell that needs the matched rate before the reference cells have run is deferred to a second pass.
State is an append-only event log, as in bench/matrix.py: a finished cell is not run again, and the
matched rate, once written, is held.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path

from . import p0 as P
from .catalog import WEIGHTS, load_manifest
from .goodput import search
from .loadgen.arrivals import make_timeline
from .loadgen.runner import SLO, LoadSpec, _pct, build_plan, run_plan, summarize, write_jsonl
from .loadgen.sampler import AdapterSampler, SamplerSpec


class Driver:
    """What the runner needs from an engine. `start` must leave a healthy server at `base_url` that knows
    the given adapters and has loaded none of them unless its registration path forces it (then
    describe()["registration"] says so)."""
    name = "engine"
    base_url = ""
    send_lag_gate = "invalidate"
    lead_s = 1.0
    load_patterns: dict | str | None = None      # a dict like P.LOAD_PATTERNS or an engine name of P.ENGINE_LOAD_PATTERNS
    events_not_before: float | None = None       # wall time the engine became ready, when its start-up logs dummy loads

    def start(self, cell: dict, adapters: dict[str, Path]) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError

    def model_field(self, adapter: str | None) -> str:
        raise NotImplementedError

    def request_fields(self) -> dict | None:
        return None

    def log_lines(self) -> list[str]:
        """The engine's log since it started (for load and evict events); empty if there is none."""
        return []

    def id_names(self) -> dict | None:
        """Internal adapter id -> name, when the engine's log names adapters by an id only."""
        return None

    def describe(self) -> dict:
        """Version, full start command, registration path, prefix-cache state: what a row must state."""
        return {}

    def run(self, plan, spec: LoadSpec) -> tuple[list, dict, list[str]]:
        """One open-loop run. Returns records, meta and extra reasons that make the run invalid (a GPU
        driver adds the foreign-load guard here)."""
        recs, meta = asyncio.run(run_plan(plan, spec, self.base_url, self.model_field, self.request_fields(),
                                          t0_abs=time.perf_counter() + self.lead_s))
        return recs, meta, []


class EventLog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.events = [json.loads(x) for x in self.path.read_text().splitlines()] if self.path.exists() else []

    def add(self, **ev) -> dict:
        ev["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with open(self.path, "a") as f:
            f.write(json.dumps(ev) + "\n")
        self.events.append(ev)
        return ev

    def last(self, event: str, cell: str) -> dict | None:
        return next((e for e in reversed(self.events) if e.get("event") == event and e.get("cell") == cell), None)


class Unservable(Exception):
    """The engine cannot serve this cell on this host (e.g. the catalog does not fit its host memory). The cell
    fails with this reason and the matrix goes on: that an engine cannot serve a catalog is a row, not a crash."""


class Deferred(Exception):
    pass


def _write(path: Path, obj) -> None:
    with open(path, "x") as f:
        json.dump(obj, f, indent=1, default=str)


def probe(driver: Driver, names: list[str], spec: LoadSpec, slo: SLO, table: dict | None, vocab, out: Path,
          host_capacity: int | None = None, min_touched: float | None = None) -> dict:
    """One run: plan (with canary probes when the spec asks for them), dispatch, summary with the canary
    verdict and the residency split. A run that asked for probes and has no passing verdict is invalid;
    so is one that touched less than `min_touched` of the catalog."""
    out.mkdir(parents=True, exist_ok=False)
    canary = table if spec.probe_fraction > 0 else None
    plan = build_plan(spec, names, vocab, canary)
    recs, meta, extra = driver.run(plan, spec)
    if extra:                                   # the foreign-load guard tripped in this run (warm-up and search runs too)
        driver.foreign_trips = getattr(driver, "foreign_trips", 0) + 1
    s = summarize(recs, spec, slo, meta, catalog=names, canary=canary, lag_gate=driver.send_lag_gate)
    reasons = list(extra)
    if spec.probe_fraction > 0 and not (s.get("canary") or {}).get("ok"):
        if not any(x.startswith("canary:") for x in s["invalid_reasons"]):
            reasons.append("canary: no verdict for a run that must carry probes")
    events = P.load_events(driver.log_lines(), driver.load_patterns, year=time.localtime(meta["t_start_wall"]).tm_year,
                           id_names=driver.id_names(), not_before=driver.events_not_before)
    res = P.residency([{"adapter": r.adapter, "t": meta["t_start_wall"] + r.scheduled_s} for r in recs], events or None,
                      capacity=host_capacity)
    counts = {k: res.count(k) for k in ("resident", "cold", "unknown", "base") if res.count(k)}
    known = counts.get("resident", 0) + counts.get("cold", 0)
    source = "engine load events" if known else ("unknown (the engine's load events do not tell: none for this stream, or "
                                                 "more adapters loaded than the host cache holds and no eviction logged)"
                                                 if events else "unknown (the engine exposed no load events)")
    s["residency"] = {
        "source": source, "counts": counts, "cold_share": counts.get("cold", 0) / known if known else None,
        "hit_rate": counts.get("resident", 0) / known if known else None,
        "latency": {k: {"n": counts[k], "ttft_s": _pct([r.ttft_s for r, x in zip(recs, res) if x == k and not r.error], (50, 95, 99)),
                        "tpot_s": _pct([r.tpot_s for r, x in zip(recs, res) if x == k and not r.error], (50, 95, 99))}
                    for k in counts if k != "base"}}
    touched = {r.adapter for r in recs if r.adapter is not None}
    s["distinct_adapters_touched"] = len(touched)
    s["catalog_touched_fraction"] = len(touched) / len(names)
    if min_touched is not None and s["catalog_touched_fraction"] < min_touched:
        reasons.append(f"cold run touched {s['catalog_touched_fraction']:.1%} of the catalog, below {min_touched:.0%}")
    if reasons:
        s["valid"], s["invalid_reasons"] = False, s["invalid_reasons"] + reasons
    write_jsonl(out / "requests.jsonl", recs)
    _write(out / "summary.json", s)
    s["_adapters"] = [r.adapter for r in recs]
    return s


def ensure_matched(events: EventLog, spec: dict) -> dict:
    """The matched rate: read from the log, or computed from the reference cells and written once."""
    try:
        m = P.resolve_matched_rate(events.events, spec)
    except ValueError as e:
        raise Deferred(str(e)) from None
    if not any(e.get("event") == "matched_rate" for e in events.events):
        events.add(event="matched_rate", matched=m)
    return m


def cold_duration(names: list[str], cell: dict, d: dict, rate: float, seed: int) -> float:
    """Length of a cold run: P.coverage_duration, then extended in steps of 10 % until the adapters this
    seed's plan really draws cover the required share of the catalog (the plan is fixed before the run)."""
    need = d["cold"]["min_catalog_touched"] * len(names)
    dur = P.coverage_duration(len(names), cell["sampler"], rate, d["cold"]["min_catalog_touched"], d["duration_s"])
    for _ in range(60):
        times = make_timeline(d["arrival"], rate, dur, seed=seed, cv=d["cv"])
        if len(set(AdapterSampler(names, SamplerSpec.parse(cell["sampler"]), seed=seed).assign(times))) >= need:
            return dur
        dur = float(int(dur * 1.1) + 1)
    raise ValueError(f"no run length found that touches {d['cold']['min_catalog_touched']:.0%} of {len(names)} adapters")


def run_cell(cell: dict, matrix: dict, driver: Driver, catalog_dir: Path, table: dict, vocab, events: EventLog,
             out: Path, host_ram_bytes: int | None = None) -> dict:
    d = matrix["defaults"]
    manifest = load_manifest(catalog_dir)
    names = manifest["adapters"][: cell["n_adapters"]]
    adapters = {n: Path(catalog_dir) / n for n in names}
    slo = SLO(ttft_s=d["ttft_slo"], tpot_s=d["tpot_slo"])
    host = cell["engine_config"]["max_cpu_loras"]
    base = {"input_len": d["input_len"], "output_len": d["output_len"], "sampler": cell["sampler"],
            "arrival": d["arrival"], "cv": d["cv"], "drain_timeout_s": d.get("drain_timeout_s", 300.0)}
    scored = {"probe_fraction": d["probe_fraction"], "probe_cross_fraction": d["probe_cross_fraction"]}
    if table["catalog_hash"] != manifest["catalog_hash"]:
        raise ValueError("the canary table belongs to another catalog (hash differs): rebuild it")
    if table.get("underpowered") and not d.get("allow_underpowered_canary"):
        raise ValueError("the canary table is marked underpowered (adapters closer than twice the tolerance): "
                         "it cannot validate a run; only a smoke matrix may use it")
    if not scored["probe_fraction"] > 0:
        raise ValueError("probe_fraction must be above 0: a P0 run without canary probes is not reported")
    out.mkdir(parents=True, exist_ok=False)
    r = {"cell": cell["id"], "engine": cell["engine"], "profile": cell["profile"], "workload": cell["workload"],
         "state": cell["state"], "setting": cell["setting"], "n_adapters": len(names), "runs": {}, "invalid_reasons": [],
         "catalog": {"hash": manifest["catalog_hash"], "dtype": manifest["dtype"], "profile": manifest["profile"],
                     "bytes": sum(e["bytes"] for e in manifest["entries"][: len(names)])},
         "canary_table_for": table["catalog_hash"], "canary_underpowered": table.get("underpowered")}
    events.add(event="cell_start", cell=cell["id"], dir=str(out))
    started, matched = False, None
    try:
        if cell["state"] == "cold":
            matched = ensure_matched(events, d["matched_rate"])
            files = [p / WEIGHTS for p in adapters.values()]
            r["cold_state"] = P.cold_state(files, host_ram_bytes)
            r["cold_kind"] = cell.get("cold")                 # "disk" or "slot": matrix["engines"][..]["cold_means"]
            sample = files[:: max(1, len(files) // 8)][:8]
            r["cold_state"]["read_rate"] = P.read_rate(sample)
            P.cold_state(sample, host_ram_bytes)              # the sample was just read: evict it again
            seed = cell["seeds"][0]
            dur = cold_duration(names, cell, d, matched["rate"], seed)
            started = True
            driver.start(cell, adapters)
            r["runs"][str(seed)] = probe(driver, names, LoadSpec(rate=matched["rate"], duration_s=dur, seed=seed, **base, **scored),
                                         slo, table, vocab, out / f"matched_s{seed}", host, d["cold"]["min_catalog_touched"])
        else:
            if not cell.get("reference"):
                matched = ensure_matched(events, d["matched_rate"])     # no rate yet: wait, do not start an engine
            warm_rate = matched["rate"] if matched else float(d["goodput"]["lo"])
            started = True
            driver.start(cell, adapters)
            w = d["warm"]
            src, sim = [], P.LruSim(host)

            def window(i):
                s = probe(driver, names, LoadSpec(rate=warm_rate, duration_s=w["window_s"], seed=9000 + i, **base), slo,
                          None, vocab, out / f"warmup_{i:02d}", host)
                simulated = sim.feed(s.pop("_adapters"))        # carries its cache over from window to window
                hr = s["residency"]["hit_rate"]
                src.append("engine load events" if hr is not None else f"simulated LRU of {host} over the offered stream")
                return hr if hr is not None else simulated

            r["warm"] = P.warm_until_steady(window, w["max_windows"], w["windows"], w["tolerance"],
                                            n_per_window=warm_rate * w["window_s"])
            r["warm"]["hit_rate_source"] = src[-1] if src else None
            r["warm"]["rate"] = warm_rate
            if not r["warm"]["reached"]:
                r["invalid_reasons"].append(f"warm state not reached in {w['max_windows']} windows of {w['window_s']} s")
            elif cell.get("goodput_search"):
                prev = events.last("goodput", cell["id"])
                if prev and prev.get("goodput_rps"):
                    r["goodput"] = {"goodput_rps": prev["goodput_rps"], "reused": True}
                else:
                    g, k = d["goodput"], [0]

                    def one(rate, _):
                        k[0] += 1
                        s = probe(driver, names, LoadSpec(rate=rate, duration_s=g["duration"], seed=5000, **base), slo,
                                  None, vocab, out / f"search_{k[0]:02d}", host)
                        s.pop("_adapters")
                        return s
                    res = search(one, out, lo=g["lo"], hi=g["hi"], target=d["target_attainment"],
                                 rel_precision=g["rel_precision"], max_probes=g["max_probes"], mkdir=False)
                    r["goodput"] = {k2: res[k2] for k2 in ("goodput_rps", "upper_bound_rps", "status")}
                    if res["goodput_rps"]:
                        events.add(event="goodput", cell=cell["id"], goodput_rps=res["goodput_rps"], status=res["status"])
                        if cell.get("reference"):
                            events.add(event="reference_goodput", cell=cell["id"], goodput_rps=res["goodput_rps"])
                    else:        # no number: the cell fails and is searched again; a None is never written or held
                        r["invalid_reasons"].append(f"goodput search gave no rate: {res['status']}")
            if not r["invalid_reasons"]:
                matched = ensure_matched(events, d["matched_rate"])
                for seed in cell["seeds"]:
                    r["runs"][str(seed)] = probe(driver, names, LoadSpec(rate=matched["rate"], duration_s=d["duration_s"],
                                                                         seed=seed, **base, **scored), slo, table, vocab,
                                                 out / f"matched_s{seed}", host)
        if r["runs"]:
            r["matched_rate"] = matched
    except Deferred as e:
        r["deferred"] = str(e)
    except Unservable as e:
        r["invalid_reasons"].append(f"unservable: {e}")
    finally:
        if started:                                          # set before start(): a half-started engine is stopped too
            try:
                r["engine_row"] = driver.describe()
            except Exception as e:
                r["engine_row"] = {"error": f"{type(e).__name__}: {e}"}
            finally:
                driver.stop()
    for seed, s in r["runs"].items():
        s.pop("_adapters", None)
        r["invalid_reasons"] += [f"seed {seed}: {x}" for x in s["invalid_reasons"]]
    r["valid"] = not r["invalid_reasons"] and bool(r["runs"]) and "deferred" not in r
    _write(out / "result.json", r)
    if "deferred" in r:
        events.add(event="cell_deferred", cell=cell["id"], reason=r["deferred"], dir=str(out))
    elif r["valid"]:
        events.add(event="cell_done", cell=cell["id"], dir=str(out))
    else:               # foreign_load: the guard tripped in one of the cell's runs, so the failure may not be the cell's own
        events.add(event="cell_failed", cell=cell["id"], dir=str(out), reason="; ".join(r["invalid_reasons"])[:500],
                   foreign_load=bool(getattr(driver, "foreign_trips", 0)))
    return r


def only_send_lag(reason: str | None) -> bool:
    """True when every reason of a failed cell is the client's own send lag ("N of M sends late by > 5 ms").
    Such a run says nothing about the engine, like a run with foreign load, so it does not use up one of the
    cell's two attempts (added after the first stage-1 night, 2026-12-25, when the client's monitor threads made
    every run late; docs/P0.md). A stored reason is cut at 500 characters: a cut last part is not judged."""
    if not reason or "sends late by" not in reason:
        return False
    if len(reason) >= 500:
        reason = reason[:reason.rindex(" ms)") + 4] if " ms)" in reason else reason
    left = re.sub(r"(seed \d+: )?\d+ of \d+ sends late by > \d+ ms \(allowed \d+; p99 send lag [\d.]+ ms\)", "", reason)
    return not left.strip("; ")


def parse_deadline(hhmm: str | None) -> float | None:
    """Local HH:MM -> epoch seconds of its next occurrence."""
    if not hhmm:
        return None
    h, m = (int(x) for x in hhmm.split(":"))
    now = time.localtime()
    t = time.mktime((now.tm_year, now.tm_mon, now.tm_mday, h, m, 0, 0, 0, -1))
    return t if t > time.time() else t + 86400


MAX_FAILURES = 2      # a cell that failed twice (over all invocations) is left for a person to read; a failure of a
#                       cell in which the foreign-load guard tripped is not counted: that cell is run again
GUARD_ERRORS = ("CellSkip", "GuardTripped")


def run_matrix(matrix: dict, make_driver, catalogs: dict[str, tuple[Path, dict]], vocab, events: EventLog, out_root: Path,
               stage: int | None = None, only: list[str] | None = None, host_ram_bytes: int | None = None,
               deadline: str | None = None) -> dict:
    """make_driver(cell) -> Driver. catalogs: profile -> (catalog directory, canary table).
    Two passes: cells deferred in the first (no matched rate yet) run in the second.
    A cell that fails (invalid run, engine error, guard) is recorded with its reason and not retried in
    this invocation; a later invocation tries it once more, then leaves it. A failure of a cell in which the
    foreign-load guard tripped (another process worked on the card, in any of its runs or before its launch)
    does not count towards that limit. `deadline` (local HH:MM): no
    cell starts whose estimated time would end after it."""
    out_root, until = Path(out_root), parse_deadline(deadline)
    results, failed_now = {}, set()
    for attempt in (1, 2):
        for cell in matrix["cells"]:
            cid = cell["id"]
            if (stage is not None and cell.get("stage") != stage) or (only and cid not in only):
                continue
            n_failed = sum(1 for e in events.events if e.get("event") == "cell_failed" and e.get("cell") == cid
                           and not e.get("foreign_load") and not only_send_lag(e.get("reason")))
            if events.last("cell_done", cid) or cid in failed_now or n_failed >= MAX_FAILURES:
                continue
            if until is not None:
                try:
                    rate = P.resolve_matched_rate(events.events, matrix["defaults"]["matched_rate"])["rate"]
                except ValueError:
                    rate = P.T["nominal_rate"]
                if time.time() + P.cell_seconds(cell, matrix["defaults"], rate) > until:
                    events.add(event="stopped_at_deadline", cell=cid, deadline=deadline)
                    return results
            cdir, table = catalogs[cell["profile"]]
            out, k = out_root / f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_p0_{cid}_p{attempt}", 1
            while out.exists():                         # results are never overwritten: a new name instead
                k += 1
                out = out.with_name(out.name.split("_try")[0] + f"_try{k}")
            try:
                results[cid] = run_cell(cell, matrix, make_driver(cell), cdir, table, vocab, events, out, host_ram_bytes)
            except ValueError:
                raise                                   # a wrong setup (catalog, table, matrix): stop, do not burn cells
            except Exception as e:                      # engine did not start, guard, I/O: this cell failed, go on
                events.add(event="cell_failed", cell=cid, dir=str(out), reason=f"{type(e).__name__}: {e}"[:500],
                           foreign_load=type(e).__name__ in GUARD_ERRORS)
                results[cid] = {"cell": cid, "valid": False, "invalid_reasons": [f"{type(e).__name__}: {e}"], "runs": {}}
            if not results[cid]["valid"] and "deferred" not in results[cid]:
                failed_now.add(cid)
    return results


def headline(matrix: dict, events: EventLog) -> list[dict]:
    """Goodput retained against T-32 (the P0 headline): each warm cell's goodput over the T-32 warm goodput
    of the same engine, profile and setting."""
    g = {e["cell"]: e["goodput_rps"] for e in events.events if e.get("event") == "goodput"}
    by = {(c["engine"], c["profile"], c["setting"], c["workload"]): c["id"] for c in matrix["cells"] if c["state"] == "warm"}
    rows = []
    for (eng, prof, setting, wl), cid in sorted(by.items()):
        t32 = g.get(by.get((eng, prof, setting, "t32")))
        rows.append({"cell": cid, "engine": eng, "profile": prof, "setting": setting, "workload": wl, "goodput_rps": g.get(cid),
                     "t32_goodput_rps": t32, "goodput_retained": P.goodput_retained(g.get(cid), t32)})
    return rows
