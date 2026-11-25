#!/usr/bin/env python3
"""Minimal repro: does a request's result depend on what else is in the batch?

Scores one passage on the base model alone, then the identical request while 15 other requests
(different adapters and the base model) are in flight. Repeated 5 times each way.

    .venv-bench/bin/python scripts/repro/batch_invariance.py sglang [--deterministic]
    .venv-bench/bin/python scripts/repro/batch_invariance.py vllm
"""

import argparse

from _common import TEXT, engine, max_diff, run, token_ids, write_json, distinct

ap = argparse.ArgumentParser()
ap.add_argument("engine", choices=["vllm", "sglang"])
ap.add_argument("--deterministic", action="store_true")
a = ap.parse_args()
ids = token_ids()
others = token_ids(TEXT[::-1][:300])
kw = {"deterministic": True, "max_batched_tokens": 4096} if a.deterministic else {}
with engine(a.engine, "batch-invariance" + ("-determ" if a.deterministic else ""), n_adapters=4, **kw) as (e, run_dir, names):
    alone = [run(e, [{"kind": "score", "ids": ids, "adapter": None}])[0]["logprobs"] for _ in range(5)]
    crowd = []
    for i in range(5):
        jobs = [{"kind": "score", "ids": ids, "adapter": None, "target": True}]
        jobs += [{"kind": "score", "ids": others, "adapter": names[j % 4] if j % 5 else None} for j in range(15)]
        res = run(e, jobs, concurrent=True)
        crowd.append(next(r for r in res if r.get("target"))["logprobs"])
    out = {"alone_distinct": distinct(alone), "crowd_distinct": distinct(crowd),
           "max_abs_diff_alone_vs_crowd": max(max_diff(alone[0], c) for c in crowd),
           "same_alone_and_crowd": distinct(alone + crowd) == 1}
    print(out, flush=True)
    write_json(run_dir / "repro.json", {"engine": a.engine, "deterministic": a.deterministic, **out})
