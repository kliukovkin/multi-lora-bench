#!/usr/bin/env python3
"""Minimal repro (GPU; only with the owner's go-ahead): vllm:lora_requests_info series growth.

Launches vLLM (equal-KV stage-0 config) with 32 registered adapters, sends 6 req/s for --minutes over
random adapters, and every 30 s records the /metrics size and the number of lora_requests_info series.
    source env.sh && .venv-bench/bin/python scripts/repro/vllm_metrics_cardinality.py --minutes 10
    # another release: --engine-venv .venv-vllm-0.35
"""
import argparse, asyncio, json, time, urllib.request
import numpy as np
from _common import engine, write_json
from bench.loadgen.runner import LoadSpec, build_plan, run_plan

ap = argparse.ArgumentParser()
ap.add_argument("--minutes", type=float, default=10)
ap.add_argument("--engine-venv", default=None, help="pinned vLLM venv, e.g. .venv-vllm-0.35 (default .venv-vllm)")
a = ap.parse_args()
kw = {"engine_venv": a.engine_venv} if a.engine_venv else {}
tag = "metrics-cardinality" + (f"-{a.engine_venv.removeprefix('.venv-vllm-')}" if a.engine_venv else "")
with engine("vllm", tag, n_adapters=8, **kw) as (e, run_dir, names):
    vocab = np.arange(1000, 50000)
    series = []
    t_end = time.time() + 60 * a.minutes
    k = 0
    while time.time() < t_end:
        spec = LoadSpec(rate=6, duration_s=30, input_len=128, output_len=32, sampler="uniform", seed=k)
        asyncio.run(run_plan(build_plan(spec, names, vocab), spec, e.base_url, e.model_field))
        text = urllib.request.urlopen(f"{e.base_url}/metrics").read().decode()
        n = sum(1 for l in text.splitlines() if l.startswith("vllm:lora_requests_info"))
        series.append({"t_s": round(30 * (k + 1)), "metrics_bytes": len(text), "lora_requests_info_series": n})
        print(json.dumps(series[-1]), flush=True)
        k += 1
    write_json(run_dir / "repro.json", {"series": series})
