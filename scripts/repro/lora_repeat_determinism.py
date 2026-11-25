#!/usr/bin/env python3
"""Minimal repro: are identical, sequential, single LoRA requests bit-identical?

Sends the same teacher-forced scoring request (prompt logprobs over a 53-token passage) N times,
one at a time, for the base model and for one all-linear rank-16 adapter. Reports how many distinct
logprob vectors came back and the largest per-token difference.

    source env.sh
    .venv-bench/bin/python scripts/repro/lora_repeat_determinism.py vllm
    .venv-bench/bin/python scripts/repro/lora_repeat_determinism.py vllm --env VLLM_BATCH_INVARIANT=1
    .venv-bench/bin/python scripts/repro/lora_repeat_determinism.py sglang
    .venv-bench/bin/python scripts/repro/lora_repeat_determinism.py sglang --deterministic
Expected on stage 0 (see STAGE0.md): vLLM base 1 distinct, vLLM adapter >1 distinct (split-K atomics
in the LoRA shrink kernel); with VLLM_BATCH_INVARIANT=1 both 1 distinct.
"""

import argparse

from _common import engine, max_diff, run, token_ids, write_json, distinct

ap = argparse.ArgumentParser()
ap.add_argument("engine", choices=["vllm", "sglang"])
ap.add_argument("-n", type=int, default=10)
ap.add_argument("--env", action="append", default=[], help="KEY=VALUE for the engine process")
ap.add_argument("--deterministic", action="store_true")
a = ap.parse_args()
ids = token_ids()
env = dict(kv.split("=", 1) for kv in a.env)
tag = "repeat-determinism" + ("-determ" if a.deterministic else "") + "".join(f"-{k}" for k in env)
kw = {"extra_env": env, "deterministic": a.deterministic}
if a.deterministic:
    kw["max_batched_tokens"] = 4096
with engine(a.engine, tag, n_adapters=1, **kw) as (e, run_dir, names):
    out = {}
    for adapter in (None, names[0]):
        res = run(e, [{"kind": "score", "ids": ids, "adapter": adapter}] * a.n)
        v = [r["logprobs"] for r in res]
        out[adapter or "base"] = {"n": a.n, "distinct": distinct(v), "max_abs_diff_vs_first": max(max_diff(v[0], x) for x in v)}
        print(f"{adapter or 'base':10s} distinct={out[adapter or 'base']['distinct']}/{a.n} "
              f"max|diff|={out[adapter or 'base']['max_abs_diff_vs_first']:.6f}", flush=True)
    write_json(run_dir / "repro.json", {"engine": a.engine, "env": env, "deterministic": a.deterministic, "results": out})
