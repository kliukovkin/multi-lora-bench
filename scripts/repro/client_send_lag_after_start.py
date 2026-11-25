#!/usr/bin/env python3
"""Minimal repro: client send-lag spikes in the first minutes after an engine starts.

Seen in the stage-0 goodput searches: SGLang's first 90 s probe at 2 req/s had 3-5 requests with
10-60 ms send lag (p99 > 5 ms gate), later probes had none; vLLM never did. This script launches
an engine exactly like the cell (128 all-linear rank-16 adapters registered, same warmup), then
runs W consecutive 60 s open-loop windows at 2 req/s (Zipf 1.2, 512 in / 128 out) and records per
window: send-lag spikes, and CPU seconds used by the engine's process group and by this client
(from /proc, sampled every 0.5 s, peak 0.5 s CPU% reported).

    source env.sh
    .venv-bench/bin/python scripts/repro/client_send_lag_after_start.py sglang
    .venv-bench/bin/python scripts/repro/client_send_lag_after_start.py vllm
"""

import argparse
import asyncio
import json
import os
import threading
import time
from pathlib import Path

from _common import REPO, require_repo_env  # noqa: F401  (sets sys.path)
from bench.cell import load_catalog, warmup
from bench.engines.base import EngineConfig, make_engine
from bench.loadgen.prompts import ordinary_token_ids
from bench.loadgen.runner import LoadSpec, build_plan, run_plan
from bench.results import new_run_dir, snapshot_env, write_json

TICK = os.sysconf("SC_CLK_TCK")


def pgid_cpu_s(pgid: int) -> float:
    tot = 0
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            f = (p / "stat").read_text().rsplit(")", 1)[1].split()
            if int(f[2]) == pgid:            # field 5 (pgrp) -> index 2 after the comm split
                tot += int(f[11]) + int(f[12])   # utime + stime
        except (OSError, IndexError, ValueError):
            pass
    return tot / TICK


def self_cpu_s() -> float:
    t = os.times()
    return t.user + t.system


class Sampler(threading.Thread):
    def __init__(self, pgid):
        super().__init__(daemon=True)
        self.pgid, self.samples, self.stop = pgid, [], threading.Event()

    def run(self):
        while not self.stop.is_set():
            self.samples.append((time.time(), pgid_cpu_s(self.pgid), self_cpu_s()))
            time.sleep(0.5)


def window_stats(samples, t0, t1):
    s = [x for x in samples if t0 <= x[0] <= t1]
    if len(s) < 2:
        return {}
    eng = [(b[1] - a[1]) / (b[0] - a[0]) * 100 for a, b in zip(s, s[1:])]
    cli = [(b[2] - a[2]) / (b[0] - a[0]) * 100 for a, b in zip(s, s[1:])]
    return {"engine_cpu_pct_mean": round(sum(eng) / len(eng), 1), "engine_cpu_pct_peak_0.5s": round(max(eng), 1),
            "client_cpu_pct_mean": round(sum(cli) / len(cli), 1)}


def main():
    require_repo_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("engine", choices=["vllm", "sglang"])
    ap.add_argument("--windows", type=int, default=6)
    ap.add_argument("--rate", type=float, default=2.0)
    a = ap.parse_args()
    adapters_dir = REPO / "adapters" / "qwen3-1.7b-r16-all-128"
    manifest = json.loads((adapters_dir / "manifest.json").read_text())
    adapters = load_catalog(adapters_dir, None)
    run_dir = new_run_dir(a.engine, "repro-send-lag-after-start")
    print(f"run dir: {run_dir}", flush=True)
    snapshot_env(run_dir, {"vllm": ".venv-vllm", "sglang": ".venv-sglang"}[a.engine])
    cfg = EngineConfig(model=manifest["base_model"], lora_target_modules=manifest["target_modules"], max_lora_rank=16)
    from transformers import AutoTokenizer
    vocab = ordinary_token_ids(AutoTokenizer.from_pretrained(cfg.model))
    e = make_engine(a.engine, cfg, run_dir)
    out = []
    try:
        e.launch_calibrated()
        e.register_adapters(adapters)
        sampler = Sampler(os.getpgid(e.proc.pid))
        sampler.start()
        t_ready = time.time()
        warmup(e, list(adapters), vocab, run_dir / "warmup")
        for w in range(a.windows):
            spec = LoadSpec(rate=a.rate, duration_s=60, input_len=512, output_len=128, sampler="zipf:1.2", seed=100 + w)
            plan = build_plan(spec, list(adapters), vocab)
            t0 = time.time()
            recs, meta = asyncio.run(run_plan(plan, spec, e.base_url, e.model_field))
            t1 = time.time()
            lags = sorted((r.send_lag_s or 0) * 1000 for r in recs)
            spikes = [(round(r.scheduled_s, 2), round(r.send_lag_s * 1000, 1)) for r in recs if (r.send_lag_s or 0) > 0.005]
            row = {"window": w, "minutes_since_ready": round((t0 - t_ready) / 60, 2), "n": len(recs),
                   "spikes_gt_5ms": spikes, "p99_ms": round(lags[int(0.99 * (len(lags) - 1))], 2),
                   "max_ms": round(lags[-1], 1), "errors": sum(1 for r in recs if r.error),
                   **window_stats(sampler.samples, t0, t1)}
            out.append(row)
            print(json.dumps(row), flush=True)
        sampler.stop.set()
        write_json(run_dir / "cpu_samples.json", sampler.samples)
    finally:
        e.shutdown()
        write_json(run_dir / "engine.json", e.info)
        write_json(run_dir / "repro.json", {"engine": a.engine, "rate": a.rate, "windows": out})


if __name__ == "__main__":
    main()
