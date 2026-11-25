#!/usr/bin/env python3
"""Client capacity against the null server (CPU only; Task 4, item 3).

For n_shards in --shards, ramp the offered rate geometrically until the run fails the per-shard
send-lag gate (p99 <= 5 ms) or has errors; record the highest rate that passed. Writes
results/<ts>_null_client-capacity/. Usage: .venv-bench/bin/python scripts/analysis/client_capacity.py
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench.loadgen import nullserver  # noqa: E402
from bench.loadgen.runner import SLO, LoadSpec  # noqa: E402
from bench.loadgen.sharded import run_sharded, summarize_sharded  # noqa: E402
from bench.results import new_run_dir, write_json  # noqa: E402

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default="1,2,4,8")
    ap.add_argument("--start", type=float, default=50)
    ap.add_argument("--factor", type=float, default=1.5)
    ap.add_argument("--max-rate", type=float, default=4000)
    ap.add_argument("--duration", type=float, default=20)
    ap.add_argument("--server-procs", type=int, default=8)
    ap.add_argument("--ttft", type=float, default=0.05)
    ap.add_argument("--itl", type=float, default=0.01)
    ap.add_argument("--output-len", type=int, default=128)
    ap.add_argument("--input-len", type=int, default=512)
    a = ap.parse_args()

    port = 8100
    servers = nullserver.start(port, a.server_procs, a.ttft, a.itl)
    time.sleep(3)
    run_dir = new_run_dir("null", "client-capacity")
    catalog = [f"a{i:04d}" for i in range(128)]
    vocab = np.arange(1000, 50000)
    rows, best = [], {}
    try:
        for n in [int(x) for x in a.shards.split(",")]:
            rate = a.start
            best[n] = None
            while rate <= a.max_rate:
                spec = LoadSpec(rate=rate, duration_s=a.duration, input_len=a.input_len, output_len=a.output_len,
                                sampler="zipf:1.2", seed=1, request_timeout_s=120, drain_timeout_s=60)
                recs, meta = run_sharded(spec, catalog, vocab, f"http://127.0.0.1:{port}", lambda x: x or "base", n)
                s = summarize_sharded(recs, spec, SLO(ttft_s=10, tpot_s=1), meta)
                row = {"shards": n, "rate": rate, "n": s["n_planned"], "valid": s["valid"], "errors": s["n_errors"],
                       "lag_p99_ms": s["send_lag_s"]["p99"] * 1000, "lag_max_ms": s["send_lag_s"]["max"] * 1000,
                       "worst_shard_p99_ms": max(x["send_lag_p99_s"] for x in s["shards"]) * 1000,
                       "ttft_p50_ms": (s["ttft_s"] or {}).get("p50", float("nan")) * 1000,
                       "ttft_p99_ms": (s["ttft_s"] or {}).get("p99", float("nan")) * 1000,
                       "achieved_send_rate": s["achieved_send_rate"], "reasons": s["invalid_reasons"][:2]}
                rows.append(row)
                print(json.dumps(row), flush=True)
                if not s["valid"]:
                    break
                best[n] = rate
                rate = round(rate * a.factor, 1)
    finally:
        for p in servers:
            p.terminate()
    write_json(run_dir / "capacity.json", {"args": vars(a), "cpu_count": os.cpu_count(), "best_rate_within_gate": best,
                                           "runs": rows})
    print("best rate within gate by shards:", best, "->", run_dir)


if __name__ == "__main__":   # required: spawned children re-import this file
    main()
