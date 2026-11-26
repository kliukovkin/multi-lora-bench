"""Run one benchmark cell: launch engine, register a catalog, warm up, then either a single
open-loop load run (`load`) or a goodput search (`goodput`). Everything lands in a new
immutable results/<ts>_<engine>_<tag>/ directory (docs/DESIGN.md).

    source env.sh
    .venv-bench/bin/python -m bench.cell load --engine vllm --adapters adapters/qwen3-1.7b-r16-all-128 \
        --rate 2 --duration 30 --input-len 512 --output-len 128 --sampler zipf:1.2 --tag try
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import traceback
from dataclasses import asdict, fields
from pathlib import Path

from . import guard as G
from .engines.base import Engine, EngineConfig, make_engine
from .loadgen.prompts import ordinary_token_ids
from .loadgen.runner import SLO, LoadSpec, build_plan, run_plan, summarize, write_jsonl
from .repo_env import require_repo_env
from .results import new_run_dir, snapshot_env, write_json


def load_catalog(adapters_dir: Path, n: int | None) -> dict[str, Path]:
    manifest = json.loads((adapters_dir / "manifest.json").read_text())
    names = manifest["adapters"][: n or None]
    return {name: adapters_dir / name for name in names}


def engine_config_from(args, manifest: dict) -> EngineConfig:
    cfg = EngineConfig(model=manifest["base_model"], max_lora_rank=max(manifest.get("max_rank") or 0, 1),
                       lora_target_modules=manifest["target_modules"])
    for f in fields(EngineConfig):
        v = getattr(args, f"ec_{f.name}", None)
        if v is not None:
            setattr(cfg, f.name, v)
    return cfg


GUARD = G.GuardThresholds()


def run_load(engine: Engine, catalog: list[str], spec: LoadSpec, slo: SLO, out: Path, vocab) -> dict:
    """One open-loop run. Writes requests.jsonl, plan.json, guard.json, summary.json into `out` (new dir).
    Raises GuardTripped (after writing everything) if foreign load was detected."""
    out.mkdir(parents=False, exist_ok=False)
    plan = build_plan(spec, catalog, vocab)
    write_json(out / "plan.json", {"spec": asdict(spec), "n": len(plan),
                                   "requests": [{"id": p.id, "scheduled_s": p.scheduled_s, "adapter": p.adapter}
                                                for p in plan]})
    pre_idle = G.idle_window(GUARD)
    mon = G.Monitor(engine_pgid=engine.proc.pid if engine.proc else None)
    mon.start()
    try:
        recs, meta = asyncio.run(run_plan(plan, spec, engine.base_url, engine.model_field, engine.extra_request_fields()))
    finally:
        mon.stop()
    post_idle = G.idle_window(GUARD)
    ref = engine.info.get("guard_ref_used_mib")      # None during warmup
    swing = engine.info["guard_calibration"]["swing_mib"]
    verdict = G.evaluate(pre_idle + mon.gpu + post_idle, ref_used_mib=ref, swing_mib=swing, th=GUARD,
                         idle_windows=[pre_idle, post_idle])
    write_json(out / "guard.json", {"verdict": verdict, "thresholds": asdict(GUARD), "cpu_summary": G.cpu_summary(mon.cpu),
                                    "pre_idle": pre_idle, "post_idle": post_idle, "gpu": mon.gpu, "cpu": mon.cpu,
                                    "ref_used_mib": ref, "desktop_swing_mib": swing,
                                    "prelaunch_used_mib": engine.info["gpu_before_launch_mib"]["used"]})
    write_jsonl(out / "requests.jsonl", recs)
    s = summarize(recs, spec, slo, meta)
    s["guard"] = {k: verdict[k] for k in ("tripped", "reasons", "mem_growth_over_ref_mib", "idle_util_max_pct")}
    s["host_cpu"] = G.cpu_summary(mon.cpu)
    if verdict["tripped"]:
        s["valid"] = False
        s["invalid_reasons"] = s["invalid_reasons"] + ["foreign-load guard: " + r for r in verdict["reasons"]]
    s["kv_after_run"] = engine.kv_cache_info()
    write_json(out / "summary.json", s)
    if verdict["tripped"]:
        raise G.GuardTripped(f"{out}: " + "; ".join(verdict["reasons"]))
    return s


def high_water(engine: Engine, adapters: dict, vocab, out: Path, cell: dict) -> int:
    """Register the catalog, then push the engine's allocator to its working peak (DECISIONS.md C2):
      phase 1: burst of 2 x max_batch_size requests at once, 1024 in / 64 out, adapters uniform;
      phase 2: the cell's own workload (its lengths and sampler) open-loop at an overload rate for
               12 s, drained to completion - mixed chunked-prefill + decode steps allocate memory
               that a pure burst does not (SGLang +974 MiB on stage 0).
    Returns peak total GPU MiB in use over both phases and the idle window after. Kept, never scored."""
    out.mkdir(parents=False, exist_ok=False)
    engine.info["kv_before_register"] = engine.kv_cache_info()
    engine.register_adapters(adapters)
    n = 2 * engine.cfg.max_batch_size
    phases = [("burst", LoadSpec(rate=4000.0, duration_s=n / 4000.0, input_len=min(1024, engine.cfg.max_model_len - 128),
                                 output_len=64, sampler="uniform", seed=777)),
              ("cell_overload", LoadSpec(rate=32.0, duration_s=12.0, input_len=cell["input_len"],
                                         output_len=cell["output_len"], sampler=cell["sampler"], seed=778))]
    report, peak = {}, 0
    for name, spec in phases:
        plan = build_plan(spec, list(adapters), vocab)
        mon = G.Monitor(engine_pgid=engine.proc.pid if engine.proc else None, period_s=0.25)
        mon.start()
        try:
            recs, meta = asyncio.run(run_plan(plan, spec, engine.base_url, engine.model_field, engine.extra_request_fields()))
        finally:
            mon.stop()
        idle = G.idle_window(GUARD)
        p = max(x["used_mib"] for x in mon.gpu + idle)
        peak = max(peak, p)
        write_jsonl(out / f"{name}_requests.jsonl", recs)
        report[name] = {"spec": asdict(spec), "n_requests": len(plan), "errors": sum(1 for r in recs if r.error),
                        "peak_used_mib": p, "gpu": mon.gpu, "idle_after": idle}
    write_json(out / "high_water.json", {"peak_used_mib": peak, "kv_after_register": engine.info.get("kv_after_register"),
                                         "phases": report})
    return peak


def warmup(engine: Engine, catalog: list[str], vocab, out: Path, n_adapters: int = 16) -> dict:
    """Short closed burst touching the first n adapters plus base; L=4. Recorded, never scored."""
    spec = LoadSpec(rate=50, duration_s=max(0.5, (n_adapters + 1) / 50), input_len=64, output_len=4,
                    sampler="uniform", seed=12345)
    return run_load(engine, catalog[:n_adapters], spec, SLO(), out, vocab)


def main(argv=None):
    require_repo_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["load", "goodput"])
    ap.add_argument("--engine", required=True, choices=["vllm", "sglang"])
    ap.add_argument("--adapters", type=Path, required=True)
    ap.add_argument("--n-adapters", type=int)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--input-len", type=int, default=512)
    ap.add_argument("--output-len", type=int, default=128)
    ap.add_argument("--sampler", default="zipf:1.2")
    ap.add_argument("--arrival", default="poisson", choices=["poisson", "gamma"])
    ap.add_argument("--cv", type=float)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rate", type=float, help="load mode: request rate (req/s)")
    ap.add_argument("--duration", type=float, default=90.0)
    ap.add_argument("--ttft-slo", type=float, default=1.0)
    ap.add_argument("--tpot-slo", type=float, default=0.050)
    ap.add_argument("--attainment", type=float, default=0.95)
    ap.add_argument("--rate-lo", type=float, default=0.5)
    ap.add_argument("--rate-hi", type=float, default=4.0)
    ap.add_argument("--rel-precision", type=float, default=0.10)
    ap.add_argument("--max-probes", type=int, default=10)
    for f in fields(EngineConfig):
        if f.name == "seed":      # one master seed drives both the load plan and the engine
            continue
        if f.type in ("int", "float", "str", "bool"):
            kind = {"int": int, "float": float, "str": str}.get(f.type)
            if f.type == "bool":
                ap.add_argument(f"--{f.name.replace('_', '-')}", dest=f"ec_{f.name}", action="store_true", default=None)
            else:
                ap.add_argument(f"--{f.name.replace('_', '-')}", dest=f"ec_{f.name}", type=kind)
    ap.add_argument("--engine-arg", action="append", default=[], help="extra engine CLI arg (repeatable)")
    args = ap.parse_args(argv)

    manifest = json.loads((args.adapters / "manifest.json").read_text())
    adapters = load_catalog(args.adapters, args.n_adapters)
    catalog = list(adapters)
    cfg = engine_config_from(args, manifest)
    cfg.extra_args = list(args.engine_arg)
    cfg.seed = args.seed
    run_dir = new_run_dir(args.engine, args.tag)
    print(f"run dir: {run_dir}", flush=True)
    snapshot_env(run_dir, {"vllm": ".venv-vllm", "sglang": ".venv-sglang"}[args.engine])
    write_json(run_dir / "cell.json", {"argv": argv, "args": {k: str(v) for k, v in vars(args).items()},
                                       "engine_config": cfg.to_dict(), "adapter_manifest": manifest | {"entries": None},
                                       "catalog_size": len(catalog)})
    from transformers import AutoTokenizer
    vocab = ordinary_token_ids(AutoTokenizer.from_pretrained(cfg.model))
    slo = SLO(ttft_s=args.ttft_slo, tpot_s=args.tpot_slo)
    engine = make_engine(args.engine, cfg, run_dir)
    result: dict = {"mode": args.mode}
    try:
        print(f"guard: {GUARD.calibration_s:.0f} s idle desktop calibration ...", flush=True)
        pre = G.calibrate(GUARD)
        write_json(run_dir / "guard_calibration.json", pre)
        engine.info["guard_calibration"] = {k: pre[k] for k in ("used_min_mib", "used_max_mib", "swing_mib", "baseline_mib",
                                                                "util_pct_max", "mem_limit_mib", "n_samples",
                "foreign_mem_mib", "foreign_mem_abs_max_mib")}
        print(f"guard: desktop {pre['used_min_mib']}-{pre['used_max_mib']} MiB (swing {pre['swing_mib']}), "
              f"limit {pre['mem_limit_mib']} MiB, util max {pre['util_pct_max']}%", flush=True)
        if pre["tripped"]:
            raise G.GuardTripped("pre-launch: " + "; ".join(pre["reasons"]))
        cell_wl = {"input_len": args.input_len, "output_len": args.output_len, "sampler": args.sampler}
        engine.launch_calibrated(after_ready=lambda e, k: high_water(e, adapters, vocab, run_dir / f"high_water_{k}", cell_wl))
        cal = engine.info["calibration"][-1]
        print(f"ready in {engine.info['startup_s']}s; registered {len(adapters)} adapters; "
              f"KV {engine.info['kv_after_register']}; loaded peak {cal['loaded_peak_footprint_gib']} GiB "
              f"(ready {cal['ready_footprint_gib']} GiB, calibrated={engine.info['budget_calibrated']})", flush=True)
        w = warmup(engine, catalog, vocab, run_dir / "warmup")
        result["warmup_valid"] = w["valid"]
        ref_w = G.idle_window(GUARD)
        engine.info["guard_ref_used_mib"] = max(x["used_mib"] for x in ref_w)
        engine.info["guard_ref_samples"] = ref_w
        base = dict(input_len=args.input_len, output_len=args.output_len, sampler=args.sampler, arrival=args.arrival,
                    cv=args.cv, seed=args.seed, duration_s=args.duration)
        if args.mode == "load":
            s = run_load(engine, catalog, LoadSpec(rate=args.rate, **base), slo, run_dir / "load", vocab)
            result["summary"] = s
            print(json.dumps({k: s[k] for k in ("valid", "invalid_reasons", "n_planned", "slo_attainment")}), flush=True)
        else:
            from .goodput import search
            result["goodput"] = search(lambda rate, d: run_load(engine, catalog, LoadSpec(rate=rate, **base), slo, d, vocab),
                                       run_dir, lo=args.rate_lo, hi=args.rate_hi, target=args.attainment,
                                       rel_precision=args.rel_precision, max_probes=args.max_probes)
    except G.GuardTripped as e:
        result["error"] = f"GuardTripped: {e}"
        result["guard_tripped"] = True
        print(f"FOREIGN-LOAD GUARD TRIPPED, stopping (no retry): {e}", flush=True)
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
        result["traceback"] = traceback.format_exc()
        print(result["traceback"], flush=True)
    finally:
        engine.info["kv_final"] = None
        try:
            if engine.proc is not None and engine.proc.poll() is None:
                engine.info["kv_final"] = engine.kv_cache_info()
        except Exception as e:  # recorded, not hidden
            engine.info["kv_final"] = f"error: {e}"
        engine.shutdown()
        if engine.info.get("guard_calibration") and engine.info.get("gpu_before_launch_mib"):
            cal = engine.info["guard_calibration"]
            post = G.postrun_check(cal["baseline_mib"], cal["swing_mib"], GUARD)
            write_json(run_dir / "guard_postrun.json", post)
            result["postrun_guard"] = {k: post[k] for k in ("tripped", "reasons", "residual_mib", "mem_limit_mib", "util_pct_max")}
            if post["tripped"]:
                result["valid"] = False
                result["guard_tripped"] = True
                result["error"] = (result.get("error") or "") + " | post-run foreign-load guard: " + "; ".join(post["reasons"])
                print(f"FOREIGN-LOAD GUARD TRIPPED after shutdown; every probe of this cell is invalid: {post['reasons']}",
                      flush=True)
        write_json(run_dir / "engine.json", engine.info)
        result["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        write_json(run_dir / "result.json", result)
        print(f"shutdown: {engine.info.get('shutdown')}; wrote {run_dir}", flush=True)
    if result.get("guard_tripped"):
        raise SystemExit(3)
    return result


if __name__ == "__main__":
    main()
