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
        return any(e["event"] == "cell_done" and e["cell"] == cell_id for e in self.events)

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
        self.check_time(spec.duration_s + 120)
        out = self.run_dir / "probes" / f"{self.n:02d}_{key.replace(':', '_')}"
        self.n += 1
        out.mkdir(parents=True, exist_ok=False)
        s = run_probe(self.engine, self.catalog, spec, self.slo, out, self.vocab)
        self.events.add(event="probe_done", cell=self.cell_id, key=key, dir=str(out.relative_to(REPO)),
                        valid=s["valid"], stationary=s["stationary"], attainment=s["slo_attainment"])
        print(f"    [{key}] rate={spec.rate:g} valid={s['valid']} stationary={s['stationary']} "
              f"attain={s['slo_attainment']:.3f} fails={s['slo_fail_terms']} kv_max={(s['engine_metrics'] or {}).get('kv_usage')}",
              flush=True)
        if s.get("guard", {}).get("tripped"):
            raise G.GuardTripped(f"{out}: " + "; ".join(s["guard"]["reasons"]))
        return s


def run_probe(engine, catalog, spec: LoadSpec, slo: SLO, out: Path, vocab) -> dict:
    plan = build_plan(spec, catalog, vocab)
    write_json(out / "plan.json", {"spec": asdict(spec), "n": len(plan),
                                   "requests": [{"id": p.id, "scheduled_s": p.scheduled_s, "adapter": p.adapter} for p in plan]})
    pre_idle = G.idle_window(GUARD)
    mon = G.Monitor(engine_pgid=engine.proc.pid if engine.proc else None)
    scr = Scraper(engine.base_url)
    mon.start()
    scr.start()
    try:
        recs, meta = asyncio.run(run_plan(plan, spec, engine.base_url, engine.model_field, engine.extra_request_fields()))
    finally:
        scr.stop()
        mon.stop()
    post_idle = G.idle_window(GUARD)
    ref = engine.info.get("guard_ref_used_mib")
    swing = engine.info["guard_calibration"]["swing_mib"]
    verdict = G.evaluate(pre_idle + mon.gpu + post_idle, ref_used_mib=ref, swing_mib=swing, th=GUARD,
                         idle_windows=[pre_idle, post_idle])
    em = scr.summary(meta["t_start_wall"])
    waiting = [(t, v) for t, v in em["series"]["waiting"]]
    s = summarize(recs, spec, slo, meta, catalog=catalog, engine_waiting=waiting, expected_model=engine.response_model)
    s["guard"] = {k: verdict[k] for k in ("tripped", "reasons", "mem_growth_over_ref_mib", "idle_util_max_pct")}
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
    write_jsonl(out / "requests.jsonl", recs)
    write_json(out / "engine_metrics.json", em)
    write_json(out / "guard.json", {"verdict": verdict, "pre_idle": pre_idle, "post_idle": post_idle, "gpu": mon.gpu,
                                    "cpu": mon.cpu, "ref_used_mib": ref, "desktop_swing_mib": swing})
    write_json(out / "summary.json", s)
    return s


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
    run_dir = new_run_dir(c["engine"], f"{matrix_name}-{cell_id}")
    print(f"=== cell {cell_id} -> {run_dir.relative_to(REPO)}", flush=True)
    events.add(event="cell_start", cell=cell_id, dir=str(run_dir.relative_to(REPO)))
    snapshot_env(run_dir, {"vllm": ".venv-vllm", "sglang": ".venv-sglang"}[c["engine"]])
    write_json(run_dir / "cell.json", {"matrix": matrix_name, "cell": c, "engine_config": ec.to_dict(),
                                       "catalog_size": len(catalog)})
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ec.model)
    vocab = ordinary_token_ids(tok)
    slo = SLO(ttft_s=c.get("ttft_slo", 1.0), tpot_s=c.get("tpot_slo", 0.050))
    engine = make_engine(c["engine"], ec, run_dir)
    result = {"cell": cell_id}
    fatal = None
    try:
        cal = G.calibrate(GUARD)
        write_json(run_dir / "guard_calibration.json", cal)
        engine.info["guard_calibration"] = {k: cal[k] for k in ("used_min_mib", "used_max_mib", "swing_mib", "baseline_mib",
                                                                "util_pct_max", "mem_limit_mib", "n_samples")}
        if cal["tripped"]:
            raise G.GuardTripped("pre-launch: " + "; ".join(cal["reasons"]))
        wl = {"input_len": c["input_len"], "output_len": c["output_len"], "sampler": c.get("sampler", "zipf:1.2")}
        engine.launch_calibrated(after_ready=lambda e, k: high_water(e, adapters, vocab, run_dir / f"high_water_{k}", wl),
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
        result["adapter_check_start"] = verify_adapters_applied(engine, catalog, tok)
        ctx = Ctx(engine, catalog, vocab, slo, events, cell_id, deadline, run_dir)
        base = {k: c[k] for k in ("input_len", "output_len", "seed") if k in c}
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
        if "dense" in c:
            from .goodput import dense
            result["dense"] = dense(ctx, base, c["dense"], run_dir)
        result["adapter_check_end"] = verify_adapters_applied(engine, catalog, tok)
        result["ok"] = True
    except Deadline as e:
        result["stopped"] = f"deadline: {e}"
        fatal = "deadline"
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
            if post["tripped"]:
                result["valid"] = False
                fatal = fatal or "guard"
        write_json(run_dir / "engine.json", engine.info)
        write_json(run_dir / "result.json", result)
    if result.get("ok") and not fatal:
        events.add(event="cell_done", cell=cell_id, dir=str(run_dir.relative_to(REPO)))
    else:
        events.add(event="cell_failed", cell=cell_id, dir=str(run_dir.relative_to(REPO)),
                   reason=result.get("error") or result.get("stopped"))
    result["fatal"] = fatal
    return result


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
    a = ap.parse_args(argv)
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
