"""Matrix runner (Task 3, item 1): run a YAML list of cells with checkpoint and resume.

    source env.sh
    .venv-bench/bin/python -m bench.matrix matrices/stage0b.yaml --deadline 07:45

- State is an append-only event log `matrices/<name>.events.jsonl` (never rewritten). A cell with a
  `cell_done` event is skipped; inside a cell, a probe with a valid `probe_done` event is never rerun:
  its summary is referenced from the earlier run directory (`reused_from`).
- Every cell asserts that adapters are applied (response `model` field + logprob probe) after
  registration and again before shutdown (bench/engines/checks.py); every probe checks the response
  `model` field of every request.
- Foreign-load guard as in bench/cell.py; a trip stops the whole matrix (exit 3). An adapter-not-applied
  assertion stops it too (exit 4). The deadline stops it cleanly before a probe that would not finish.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import datetime as dt
import json
import random
import time
import traceback
from dataclasses import asdict, fields
from pathlib import Path

import yaml

from . import guard as G
from .cell import GUARD, high_water, load_catalog, warmup
from .engines.base import EngineConfig, make_engine
from .engines.checks import AdapterNotApplied, verify_adapters_applied
from .engines.metrics import Scraper, simulate_lru_misses
from .loadgen.prompts import ordinary_token_ids
from .loadgen.runner import SLO, LoadSpec, build_plan, run_plan, summarize, write_jsonl
from .repo_env import REPO, require_repo_env
from .results import new_run_dir, snapshot_env, write_json

LOADSPEC_FIELDS = {f.name for f in fields(LoadSpec)}
# Night run 2026-11-27 (Goal 1b): NVML energy accounting, set by --nvml-energy; off by default, never read by goodput
ENERGY = False


def _energy_start():
    from .energy import EnergyMeter
    return EnergyMeter().start() if ENERGY else None


def _energy_per_work(raw, recs, idle_e):
    if raw is None:
        return None
    from .energy import per_work
    ok = [r for r in recs if not r.error]
    return per_work(raw, sum(r.completion_tokens or 0 for r in ok), len(ok), (idle_e or {}).get("power_mean_w")) | {
        "idle_window": idle_e}


class Deadline(Exception):
    pass


class Events:
    def __init__(self, path: Path):
        self.path = path
        self.events = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def add(self, **ev):
        ev["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with open(self.path, "a") as f:
            f.write(json.dumps(ev) + "\n")
        self.events.append(ev)

    def cell_done(self, cell_id):
        """Done = a cell_done event not followed by a cell_reopen (C44: a done cell with an undetermined
        result is reopened by appending an event; the events file is append-only)."""
        done = False
        for e in self.events:
            if e.get("cell") == cell_id and e["event"] in ("cell_done", "cell_reopen"):
                done = e["event"] == "cell_done"
        return done

    def probe_done(self, cell_id, key):
        for e in self.events:
            if e["event"] == "probe_done" and e["cell"] == cell_id and e["key"] == key and e.get("valid"):
                return e
        return None


class Ctx:
    def __init__(self, engine, catalog, vocab, slo, events, cell_id, deadline, run_dir):
        self.engine, self.catalog, self.vocab, self.slo = engine, catalog, vocab, slo
        self.events, self.cell_id, self.deadline, self.run_dir = events, cell_id, deadline, run_dir
        self.n = 0

    def check_time(self, need_s):
        if self.deadline and time.time() + need_s > self.deadline:
            raise Deadline(f"not enough time for a {need_s:.0f} s step before the deadline")

    def probe(self, key: str, spec: LoadSpec) -> dict:
        """One open-loop probe, or the reused summary of an earlier valid run of the same key."""
        prev = self.events.probe_done(self.cell_id, key)
        if prev:
            s = json.loads((REPO / prev["dir"] / "summary.json").read_text())
            s["reused_from"] = prev["dir"]
            print(f"    [{key}] reused from {prev['dir']}", flush=True)
            return s
        def once():
            self.check_time(spec.duration_s + 120)
            out = self.run_dir / "probes" / f"{self.n:02d}_{key.replace(':', '_')}"
            self.n += 1
            out.mkdir(parents=True, exist_ok=False)
            s = run_probe(self.engine, self.catalog, spec, self.slo, out, self.vocab)
            self.events.add(event="probe_done", cell=self.cell_id, key=key, dir=str(out.relative_to(REPO)),
                            valid=s["valid"], stationary=s["stationary"], attainment=s["slo_attainment"],
                            guard_tripped=s["guard"]["tripped"], mem_growth_over_ref_mib=s["guard"]["mem_growth_over_ref_mib"])
            print(f"    [{key}] rate={spec.rate:g} valid={s['valid']} stationary={s['stationary']} "
                  f"attain={s['slo_attainment']:.3f} fails={s['slo_fail_terms']} kv_max={(s['engine_metrics'] or {}).get('kv_usage')}",
                  flush=True)
            return s, out, s["guard"]
        return guarded_retry(self, key, once)


def guarded_retry(ctx, key: str, once):
    """C43 (owner rule, 2026-11-26): a memory-only trip (utilization 0-5 %) marks the probe invalid, waits 60 s and
    retries it, up to 3 times, then skips the cell (CellSkip; the matrix continues). A utilization trip waits for
    60 s of quiet (<= 5 %) and retries; utilization still busy after 10 min stops the matrix (GuardTripped)."""
    for attempt in range(GUARD.mem_retries + 1):
        s, out, g = once()
        if not g["tripped"]:
            return s
        why = f"{out}: " + "; ".join(g["reasons"])
        ctx.events.add(event="guard_trip", cell=ctx.cell_id, key=key, attempt=attempt, util=g.get("util_tripped", False),
                       reasons=g["reasons"])
        if attempt == GUARD.mem_retries:
            raise G.CellSkip(f"guard tripped on {GUARD.mem_retries + 1} attempts of {key}; last: {why}")
        if g.get("util_tripped"):
            print(f"  GUARD (utilization) on {key}, attempt {attempt}: waiting for {GUARD.util_quiet_s:.0f} s of quiet", flush=True)
            w = G.wait_util_quiet(GUARD)
            if not w["quiet"]:
                raise G.GuardTripped(f"utilization still above {GUARD.idle_util_max_pct}% after {w['waited_s']} s; {why}")
        else:
            print(f"  GUARD (memory only) on {key}, attempt {attempt}: probe invalid, retry in {GUARD.mem_retry_wait_s:.0f} s",
                  flush=True)
            time.sleep(GUARD.mem_retry_wait_s)
    raise AssertionError("unreachable")


def run_probe(engine, catalog, spec: LoadSpec, slo: SLO, out: Path, vocab) -> dict:
    plan = build_plan(spec, catalog, vocab)
    write_json(out / "plan.json", {"spec": asdict(spec), "n": len(plan),
                                   "requests": [{"id": p.id, "scheduled_s": p.scheduled_s, "adapter": p.adapter} for p in plan]})
    quiet = {}
    if hasattr(engine, "wait_quiet"):          # pool engines: no queue, nothing in flight, no reload running
        quiet["pre_s"] = engine.wait_quiet()
    em_idle = _energy_start()
    pre_idle = G.idle_window(GUARD)
    idle_e = em_idle.stop() if em_idle else None
    mon = G.Monitor(engine_pgid=engine.proc.pid if engine.proc else None)
    scr = Scraper(engine.base_url)
    st0 = engine.probe_stats()
    mon.start()
    scr.start()
    em = _energy_start()
    try:
        recs, meta = asyncio.run(run_plan(plan, spec, engine.base_url, engine.model_field, engine.extra_request_fields()))
    finally:
        e_raw = em.stop() if em else None
        scr.stop()
        mon.stop()
    if hasattr(engine, "wait_quiet"):
        quiet["post_s"] = engine.wait_quiet()
    post_idle = G.idle_window(GUARD)
    ref = engine.info.get("guard_ref_used_mib")
    swing = engine.info["guard_calibration"]["swing_mib"]
    # C38: merged/swap engines briefly hold staged weights during every reload; that measured transient is
    # ours, so it widens the in-run memory allowance (idle-utilization and post-run checks are unchanged).
    transient = (engine.info.get("swap_transient") or {}).get("transient_mib", 0)
    verdict = G.evaluate(pre_idle + mon.gpu + post_idle, ref_used_mib=ref, swing_mib=swing + transient, th=GUARD,
                         idle_windows=[pre_idle, post_idle])
    em = scr.summary(meta["t_start_wall"])
    waiting = [(t, v) for t, v in em["series"]["waiting"]]
    s = summarize(recs, spec, slo, meta, catalog=catalog, engine_waiting=waiting, expected_model=engine.response_model,
                  lag_gate=getattr(engine, "send_lag_gate", "invalidate"))
    s["guard"] = {k: verdict[k] for k in ("tripped", "reasons", "mem_tripped", "util_tripped", "mem_growth_over_ref_mib",
                                          "mem_change_min_mib", "mem_limit_mib", "used_mib_max", "idle_util_max_pct")}
    s["guard"]["swap_transient_allowance_mib"] = transient
    # C43: observed foreign memory per probe = pre-launch desktop level + any growth over the post-warmup
    # reference (our engine's footprint is constant once warmed up, so the change is attributed to the desktop)
    base_fm = engine.info["guard_calibration"].get("foreign_mem_mib")
    s["guard"]["foreign_mem_prelaunch_mib"] = base_fm
    s["guard"]["foreign_mem_est_max_mib"] = (base_fm + max(0, verdict["mem_growth_over_ref_mib"] or 0)) if base_fm is not None else None
    if quiet:
        s["guard"]["waited_for_quiet_engine_s"] = quiet
    if e_raw is not None:
        s["energy"] = _energy_per_work(e_raw, recs, idle_e)
    s["host_cpu"] = G.cpu_summary(mon.cpu)
    if verdict["tripped"]:
        s["valid"] = False
        s["invalid_reasons"] = s["invalid_reasons"] + ["foreign-load guard: " + r for r in verdict["reasons"]]
    s["engine_metrics"] = {k: v for k, v in em.items() if k != "series"}
    order = [r.adapter for r in sorted(recs, key=lambda r: r.scheduled_s)]
    misses = simulate_lru_misses(order, engine.cfg.max_loras)
    s["adapter_slots"] = {"slots": engine.cfg.max_loras, "simulated_lru_misses": misses,
                          "simulated_lru_misses_per_s": misses / spec.duration_s,
                          "engine_running_set_entries": em.get("lora_running_set_entries"),
                          "engine_running_set_entries_per_s": (em["lora_running_set_entries"] / spec.duration_s)
                          if em.get("lora_running_set_entries") is not None else None}
    s["kv_after_run"] = engine.kv_cache_info()
    st1 = engine.probe_stats()
    if st0 is not None and st1 is not None and "swaps" in st0 and "swaps" in st1:
        s["swaps"] = {"n": st1["swaps"] - st0["swaps"], "s_total": round(st1["swap_s_total"] - st0["swap_s_total"], 3),
                      "s_each": st1["swap_s"][st0["swaps"]:], "per_s": (st1["swaps"] - st0["swaps"]) / spec.duration_s,
                      "errors": st1["errors"][len(st0["errors"]):]}
        if s["swaps"]["errors"]:
            s["valid"] = False
            s["invalid_reasons"] = s["invalid_reasons"] + [f"swap errors: {s['swaps']['errors'][:2]}"]
    write_jsonl(out / "requests.jsonl", recs)
    write_json(out / "engine_metrics.json", em)
    write_json(out / "guard.json", {"verdict": verdict, "pre_idle": pre_idle, "post_idle": post_idle, "gpu": mon.gpu,
                                    "cpu": mon.cpu, "ref_used_mib": ref, "desktop_swing_mib": swing})
    write_json(out / "summary.json", s)
    return s


def check_adapters(engine, catalog, tok) -> dict:
    """Adapter-applied assertion; the bare-base baseline serves no adapter by design, so there the check
    is the opposite: every adapter name must come back as the base model (model field)."""
    if engine.cfg.baseline == "base":
        return {"skipped": "baseline=base serves the base model for every adapter by design",
                "model_field_maps_to_base": all(engine.model_field(a) == engine.cfg.model for a in catalog)}
    return verify_adapters_applied(engine, catalog, tok)


def closed_probe(ctx, c: dict, base: dict) -> dict:
    """Fixed-concurrency throughput (Task 5 pilot), once per concurrency level; results under probes/."""
    from .loadgen.closed import ClosedSpec
    t = c["throughput"]
    out = {}
    for conc in t.get("concurrency", [16]) if isinstance(t.get("concurrency"), list) else [t.get("concurrency", 16)]:
        key = f"closed:c{conc}"
        prev = ctx.events.probe_done(ctx.cell_id, key)
        if prev:
            out[str(conc)] = json.loads((REPO / prev["dir"] / "summary.json").read_text()) | {"reused_from": prev["dir"]}
            continue
        cs = ClosedSpec(concurrency=conc, duration_s=t.get("duration", 60), input_len=base["input_len"],
                        output_len=base["output_len"], sampler=base["sampler"], seed=base.get("seed", 0) + 7,
                        warm_s=t.get("warm", 10))
        def once(cs=cs, key=key, conc=conc):
            return _closed_once(ctx, cs, key, conc)
        s = guarded_retry(ctx, key, once)
        out[str(conc)] = s
    return out


def _closed_once(ctx, cs, key, conc):
    from .loadgen.closed import run_closed, summarize_closed
    ctx.check_time(cs.duration_s + 120)
    d = ctx.run_dir / "probes" / f"{ctx.n:02d}_closed_c{conc}"
    ctx.n += 1
    d.mkdir(parents=True)
    st0 = ctx.engine.probe_stats()
    mon = G.Monitor(engine_pgid=ctx.engine.proc.pid if ctx.engine.proc else None)
    em_idle = _energy_start()
    if em_idle:
        time.sleep(GUARD.idle_settle_s + GUARD.idle_window_s)
    idle_e = em_idle.stop() if em_idle else None
    mon.start()
    em = _energy_start()
    try:
        recs, meta = asyncio.run(run_closed(cs, ctx.catalog, ctx.vocab, ctx.engine.base_url, ctx.engine.model_field,
                                            ctx.engine.extra_request_fields()))
    finally:
        e_raw = em.stop() if em else None
        mon.stop()
    s = summarize_closed(recs, cs, meta, expected_model=ctx.engine.response_model)
    if e_raw is not None:
        s["energy"] = _energy_per_work(e_raw, recs, idle_e)
    st1 = ctx.engine.probe_stats()
    if st0 and st1 and "swaps" in st0:
        s["swaps"] = {"n": st1["swaps"] - st0["swaps"], "s_total": round(st1["swap_s_total"] - st0["swap_s_total"], 3)}
    ref = ctx.engine.info.get("guard_ref_used_mib")
    # C38: the closed-loop probe gets the same measured swap-transient allowance as open-loop probes
    transient = (ctx.engine.info.get("swap_transient") or {}).get("transient_mib", 0)
    verdict = G.evaluate(mon.gpu, ref_used_mib=ref, swing_mib=ctx.engine.info["guard_calibration"]["swing_mib"] + transient,
                         th=GUARD, idle_windows=[])
    s["guard"] = {k: verdict[k] for k in ("tripped", "reasons", "mem_tripped", "util_tripped", "mem_growth_over_ref_mib",
                                          "mem_change_min_mib", "used_mib_max")}
    if verdict["tripped"]:
        s["valid"] = False
    write_jsonl(d / "requests.jsonl", recs)
    write_json(d / "summary.json", s)
    ctx.events.add(event="probe_done", cell=ctx.cell_id, key=key, dir=str(d.relative_to(REPO)), valid=s["valid"])
    print(f"    [{key}] {s['throughput_rps']:.2f} req/s, {s['output_tok_s']:.0f} tok/s, valid={s['valid']}", flush=True)
    return s, d, s["guard"]


def prep(engine, catalog, vocab, run_dir, opts):
    """Optional preparation before the probes (Task 3, item 8)."""
    rep = {}
    if opts.get("touch_all_adapters"):
        spec = LoadSpec(rate=50.0, duration_s=len(catalog) / 50.0, input_len=64, output_len=4, sampler="uniform", seed=4242)
        plan = build_plan(spec, catalog, vocab)
        names = list(catalog)
        for p, n in zip(plan, names * (len(plan) // len(names) + 1)):
            p.adapter = n                      # exactly one request per adapter, in catalog order
        recs, _ = asyncio.run(run_plan(plan, spec, engine.base_url, engine.model_field))
        (run_dir / "prep_touch").mkdir()
        write_jsonl(run_dir / "prep_touch" / "requests.jsonl", recs)
        rep["touch_all_adapters"] = {"n": len(plan), "distinct": len({p.adapter for p in plan}),
                                     "errors": sum(1 for r in recs if r.error)}
    if opts.get("batch_sweep_warmup"):
        (run_dir / "prep_batch_sweep").mkdir()
        rep["batch_sweep"] = []
        bs = 1
        while bs <= engine.cfg.max_batch_size:
            spec = LoadSpec(rate=10000.0, duration_s=bs / 10000.0, input_len=512, output_len=16, sampler="zipf:1.2",
                            seed=5000 + bs)
            plan = build_plan(spec, catalog, vocab)[:bs]
            recs, _ = asyncio.run(run_plan(plan, spec, engine.base_url, engine.model_field))
            write_jsonl(run_dir / "prep_batch_sweep" / f"bs{bs}.jsonl", recs)
            rep["batch_sweep"].append({"bs": len(plan), "errors": sum(1 for r in recs if r.error)})
            bs *= 2
    return rep


def run_cell(cell: dict, defaults: dict, events: Events, deadline: float | None, matrix_name: str) -> dict:
    c = copy.deepcopy(defaults)
    for k, v in cell.items():
        if isinstance(v, dict) and isinstance(c.get(k), dict):
            c[k] = {**c[k], **v}
        else:
            c[k] = v
    cell_id = c["id"]
    adapters_dir = REPO / c["adapters"]
    manifest = json.loads((adapters_dir / "manifest.json").read_text())
    adapters = load_catalog(adapters_dir, c.get("n_adapters"))
    catalog = list(adapters)
    ec = EngineConfig(model=manifest["base_model"], max_lora_rank=max(manifest.get("max_rank") or 1, 1),
                      lora_target_modules=manifest["target_modules"], seed=c.get("seed", 0))
    for k, v in (c.get("engine_config") or {}).items():
        setattr(ec, k, v)
    if c.get("extra_env"):
        ec.extra_env = dict(c["extra_env"])
    if ec.baseline in ("merged", "swap"):
        ec.catalog = list(catalog)
        ec.merged_dir = ec.merged_dir or str((adapters_dir / "merged").relative_to(REPO))
    run_dir = new_run_dir(c["engine"], f"{matrix_name}-{cell_id}")
    # C38: merged/swap read a full merged checkpoint per swap; on stage 0 that page-cache churn stalls the
    # whole WSL2 VM (client included). Late sends are recorded and flagged, not invalidating, for these cells.
    lag_gate = c.get("send_lag_gate", "record" if ec.baseline in ("merged", "swap") else "invalidate")
    print(f"=== cell {cell_id} -> {run_dir.relative_to(REPO)}", flush=True)
    _hook(c, cell_id)
    t_cell0 = time.time()
    events.add(event="cell_start", cell=cell_id, dir=str(run_dir.relative_to(REPO)))
    snapshot_env(run_dir, ec.engine_venv or {"vllm": ".venv-vllm", "sglang": ".venv-sglang"}[c["engine"]])
    write_json(run_dir / "cell.json", {"matrix": matrix_name, "cell": c, "engine_config": ec.to_dict(),
                                       "catalog_size": len(catalog)})
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ec.model)
    vocab = ordinary_token_ids(tok)
    slo = SLO(ttft_s=c.get("ttft_slo", 1.0), tpot_s=c.get("tpot_slo", 0.050))
    engine = make_engine(c["engine"], ec, run_dir)
    engine.send_lag_gate = lag_gate
    result = {"cell": cell_id}
    fatal = None
    try:
        for attempt in range(GUARD.mem_retries + 1):     # C43: pre-launch trips retry like probe trips
            cal = G.calibrate(GUARD)
            write_json(run_dir / ("guard_calibration.json" if attempt == 0 else f"guard_calibration_retry{attempt}.json"), cal)
            if not cal["tripped"]:
                break
            events.add(event="guard_trip", cell=cell_id, key="pre-launch", attempt=attempt, util=cal["util_tripped"],
                       reasons=cal["reasons"])
            if attempt == GUARD.mem_retries:
                raise G.CellSkip("pre-launch guard tripped on every attempt: " + "; ".join(cal["reasons"]))
            if cal["util_tripped"]:
                print(f"  GUARD (utilization) pre-launch: waiting for quiet", flush=True)
                if not G.wait_util_quiet(GUARD)["quiet"]:
                    raise G.GuardTripped("pre-launch: utilization stayed busy: " + "; ".join(cal["reasons"]))
            else:
                print(f"  GUARD (memory only) pre-launch: retry in {GUARD.mem_retry_wait_s:.0f} s", flush=True)
                time.sleep(GUARD.mem_retry_wait_s)
        engine.info["guard_calibration"] = {k: cal[k] for k in ("used_min_mib", "used_max_mib", "swing_mib", "baseline_mib",
                                                                "util_pct_max", "mem_limit_mib", "n_samples",
                "foreign_mem_mib", "foreign_mem_abs_max_mib")}
        wl = {"input_len": c["input_len"], "output_len": c["output_len"], "sampler": c.get("sampler", "zipf:1.2")}
        if c.get("high_water", True):
            after = lambda e, k: high_water(e, adapters, vocab, run_dir / f"high_water_{k}", wl)  # noqa: E731
        else:   # merged/swap: a uniform burst over 128 adapters is ~128 swaps; footprint is capped by the knob
            def after(e, k):
                e.info["kv_before_register"] = e.kv_cache_info()
                e.register_adapters(adapters)
                used = e.info["gpu_after_register_mib"]["used"]
                if hasattr(e, "measure_swap_transient"):     # C38: our own reload_weights peak, for the guard
                    tr = e.measure_swap_transient()
                    print(f"  swap transient: +{tr['per_copy_transient_mib']} MiB per copy x {tr['copies']} = "
                          f"{tr['transient_mib']} MiB allowance, over {tr['requests']} forced swaps "
                          f"({tr['seconds']} s)", flush=True)
                return used
        engine.launch_calibrated(after_ready=after,
                                 cache_workload={**wl, "catalog": c["adapters"], "n_adapters": len(catalog)})
        kv = engine.info["kv_after_register"]
        if ec.memory_arm == "equal_kv" and abs(kv["kv_tokens"] - ec.kv_tokens) > 0.01 * ec.kv_tokens:
            raise RuntimeError(f"equal_kv: engine reports {kv['kv_tokens']} KV tokens, wanted {ec.kv_tokens}")
        result["kv"] = kv
        result["calibration"] = engine.info["calibration"][-1]
        prep_opts = dict(c.get("prep") or {})
        touch = prep_opts.pop("touch_all_adapters", True)          # C22: default on
        result["prep"] = prep(engine, catalog, vocab, run_dir, prep_opts)
        warmup(engine, catalog, vocab, run_dir / "warmup")
        ref_w = G.idle_window(GUARD)
        engine.info["guard_ref_used_mib"] = max(x["used_mib"] for x in ref_w)
        result["adapter_check_start"] = check_adapters(engine, catalog, tok)
        # Owner, 2026-11-26: swap-heavy cells get a wall-time cap (`wall_cap_min`); hitting it ends the cell as
        # done-but-truncated (valid probes kept), and the matrix moves on. Capped cells run their closed-loop
        # throughput probes before the goodput search so a truncated cell still reports throughput.
        cap_min = c.get("wall_cap_min")
        cap_deadline = t_cell0 + 60 * cap_min if cap_min else None
        cell_deadline = min(x for x in (deadline, cap_deadline) if x) if (deadline or cap_deadline) else None
        ctx = Ctx(engine, catalog, vocab, slo, events, cell_id, cell_deadline, run_dir)
        base = {k: c[k] for k in ("input_len", "output_len", "seed", "drain_timeout_s") if k in c}
        base["sampler"] = c.get("sampler", "zipf:1.2")
        # C22: one untouched probe first (the cold-catalog number; only the 16 warmup adapters have been
        # used), then one request to every catalog adapter, then the scored probes.
        cold = c.get("cold_probe", {})
        if cold is not False and touch:
            rate = cold.get("rate") if isinstance(cold, dict) else None
            if rate is None:
                rate = (c["probes"][0]["rate"] if c.get("probes") else (c.get("goodput") or {}).get("lo")
                        or ((c.get("dense") or {}).get("coarse") or {}).get("lo", 4.0))
            spec = LoadSpec(rate=float(rate), duration_s=float(cold.get("duration", 90) if isinstance(cold, dict) else 90),
                            **{**base, "seed": base.get("seed", 0) + 99})
            result["cold_catalog"] = ctx.probe(f"cold:{float(rate):.4f}", spec)
        if touch:
            result["prep"].update(prep(engine, catalog, vocab, run_dir, {"touch_all_adapters": True}))
        if "probes" in c:
            result["probes"] = {}
            for p in c["probes"]:
                spec = LoadSpec(**{**base, **{k: v for k, v in p.items() if k in LOADSPEC_FIELDS},
                                   "duration_s": p.get("duration", 60.0)})
                result["probes"][p["id"]] = ctx.probe(f"probe:{p['id']}", spec)
        if "goodput" in c:
            from .goodput import search
            g = c["goodput"]
            result["goodput"] = search(
                lambda rate, d: ctx.probe(f"coarse:{rate:.4f}", LoadSpec(rate=rate, duration_s=g.get("duration", 90), **base)),
                run_dir, lo=g.get("lo", 2), hi=g.get("hi", 4), target=g.get("target", 0.95),
                rel_precision=g.get("rel_precision", 0.10), max_probes=g.get("max_probes", 12), mkdir=False)
        if cap_min and c.get("throughput"):
            result["throughput"] = closed_probe(ctx, c, base)
        if c.get("dense") and c.get("rounds"):
            # Night run 2026-11-27, regime (b): `rounds` back-to-back dense rounds on this one server, each in its
            # own subdirectory with its own event keys (cell id `<id>:r<k>`), identical workload every round
            from .goodput import dense
            result["dense_rounds"] = []
            for k in range(1, int(c["rounds"]) + 1):
                _hook(c, f"{cell_id}:r{k}")
                rd = run_dir / f"round{k:02d}"
                rd.mkdir(exist_ok=True)
                rctx = Ctx(engine, catalog, vocab, slo, events, f"{cell_id}:r{k}", cell_deadline, rd)
                t0 = time.time()
                d = dense(rctx, base, c["dense"], rd)
                result["dense_rounds"].append({"round": k, "t_start": t0, "t_end": time.time(),
                                               "goodput_rps": d.get("goodput_rps"), "bootstrap": d.get("bootstrap")})
                events.add(event="round_done", cell=cell_id, round=k, dir=str(rd.relative_to(REPO)),
                           goodput_rps=d.get("goodput_rps"))
                print(f"  round {k}: goodput {d.get('goodput_rps')} {d.get('bootstrap', {}).get('ci95') if d.get('bootstrap') else ''}",
                      flush=True)
        elif c.get("dense"):
            from .goodput import dense
            result["dense"] = dense(ctx, base, c["dense"], run_dir)
            if str(result["dense"].get("status", "")).startswith("coarse search did not bracket: undetermined"):
                # C44: no goodput number came out; fail the cell (non-fatal) so a later pass reruns it
                raise RuntimeError(f"dense: {result['dense']['status']}")
        if c.get("throughput") and not cap_min:
            result["throughput"] = closed_probe(ctx, c, base)
        result["adapter_check_end"] = check_adapters(engine, catalog, tok)
        result["ok"] = True
    except Deadline as e:
        if cap_deadline and (not deadline or cap_deadline < deadline) and time.time() < (deadline or float("inf")) - 300:
            result["truncated"] = f"wall cap {cap_min} min: {e}"
            result["ok"] = True
            print(f"  TRUNCATED: {result['truncated']}", flush=True)
        else:
            result["stopped"] = f"deadline: {e}"
            fatal = "deadline"
    except G.CellSkip as e:
        result["error"] = f"CellSkip: {e}"
        print(f"  CELL SKIPPED: {e}", flush=True)
    except G.GuardTripped as e:
        result["error"] = f"GuardTripped: {e}"
        fatal = "guard"
    except AdapterNotApplied as e:
        result["error"] = f"AdapterNotApplied: {e}"
        fatal = "adapter"
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
        result["traceback"] = traceback.format_exc()
        print(result["traceback"], flush=True)
    finally:
        try:
            result["kv_final"] = engine.kv_cache_info() if engine.proc and engine.proc.poll() is None else None
        except Exception as e:
            result["kv_final"] = f"error: {e}"
        engine.shutdown()
        if engine.info.get("guard_calibration"):
            gc_ = engine.info["guard_calibration"]
            post = G.postrun_check(gc_["baseline_mib"], gc_["swing_mib"], GUARD)
            write_json(run_dir / "guard_postrun.json", post)
            result["postrun_guard"] = {k: post[k] for k in ("tripped", "reasons", "residual_mib", "mem_limit_mib")}
            # C43: a memory-only residual is recorded, not fatal (each probe carries its own verdict); a
            # utilization trip after exit waits for quiet and stops the matrix only if it persists
            if post.get("util_tripped") and not G.wait_util_quiet(GUARD)["quiet"]:
                fatal = fatal or "guard"
        write_json(run_dir / "engine.json", engine.info)
        write_json(run_dir / "result.json", result)
    if result.get("ok") and not fatal:
        events.add(event="cell_done", cell=cell_id, dir=str(run_dir.relative_to(REPO)),
                   **({"truncated": result["truncated"]} if result.get("truncated") else {}))
    else:
        events.add(event="cell_failed", cell=cell_id, dir=str(run_dir.relative_to(REPO)),
                   reason=result.get("error") or result.get("stopped"))
    result["fatal"] = fatal
    return result


def _hook(c: dict, label: str):
    """Night run 2026-11-27: optional snapshot command (`snapshot_cmd`) at each cell / round boundary, outside
    any probe; its output is the command's business (scripts/nightrun/snapshot.sh appends a JSON line)."""
    if c.get("snapshot_cmd"):
        import subprocess
        subprocess.run([*c["snapshot_cmd"].split(), label], cwd=REPO, timeout=60, check=False)


def _undetermined(events: Events, cell_id: str) -> bool:
    """C44: a cell recorded done whose coarse search ended undetermined (pre-C44 send-lag-only invalid probes):
    either no grid at all, or a grid centred on a stale bracket (z0.8-ml64: grid at 16.97 req/s, all fails)."""
    last = [e for e in events.events if e.get("cell") == cell_id and e["event"] == "cell_done"][-1]
    try:
        r = json.loads((REPO / last["dir"] / "result.json").read_text())
    except (OSError, ValueError):
        return False
    d = r.get("dense") or {}
    return (str(d.get("status", "")).startswith("coarse search did not bracket: undetermined")
            or str((d.get("coarse") or {}).get("status", "")).startswith("undetermined"))


def parse_deadline(s: str | None) -> float | None:
    if not s:
        return None
    h, m = (int(x) for x in s.split(":"))
    now = dt.datetime.now()
    d = now.replace(hour=h, minute=m, second=0, microsecond=0)
    if d <= now:
        d += dt.timedelta(days=1)
    return d.timestamp()


def main(argv=None):
    require_repo_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("matrix", type=Path)
    ap.add_argument("--deadline", help="local HH:MM; no step starts that would end after it")
    ap.add_argument("--only", nargs="*", help="run only these cell ids")
    ap.add_argument("--nvml-energy", action="store_true", help="record NVML energy per probe (summary key `energy`)")
    a = ap.parse_args(argv)
    global ENERGY
    ENERGY = a.nvml_energy
    spec = yaml.safe_load(a.matrix.read_text())
    name = spec["name"]
    events = Events(a.matrix.parent / f"{name}.events.jsonl")
    deadline = parse_deadline(a.deadline)
    order = spec["cells"]
    if spec.get("shuffle_cells"):
        random.Random(spec.get("seed", 0)).shuffle(order)
    for cell in order:
        if a.only and cell["id"] not in a.only:
            continue
        if events.cell_done(cell["id"]) and _undetermined(events, cell["id"]):
            events.add(event="cell_reopen", cell=cell["id"], reason="C44: done before C44 with an undetermined dense result")
        if events.cell_done(cell["id"]):
            print(f"=== cell {cell['id']}: done, skipping", flush=True)
            continue
        r = run_cell(cell, spec.get("defaults", {}), events, deadline, name)
        if r["fatal"] == "guard":
            print("STOPPED: foreign-load guard tripped", flush=True)
            raise SystemExit(3)
        if r["fatal"] == "adapter":
            print("STOPPED: adapter-not-applied assertion failed", flush=True)
            raise SystemExit(4)
        if r["fatal"] == "deadline":
            print("STOPPED: deadline", flush=True)
            raise SystemExit(0)


if __name__ == "__main__":
    main()
